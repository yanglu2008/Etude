"""Route-B VLAct (`QwenPI_v4`) backbone loader with masked Cross-Attention, untied `lm_head`, and LoRA.

Zero modifications to `third_party/VLAct/`. Every `state_dict` key for pretrained parameters stays
strictly aligned with `VLAct_Qwen3PI_Robotwin_Finetune`.
"""

from __future__ import annotations

import contextlib
import copy
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoModelForCausalLM

from .tokens import ACTION_START_TOKEN_ID, THINK_END_TOKEN_ID, THINK_START_TOKEN_ID


def device_autocast(device: torch.device, dtype: torch.dtype) -> Any:
    """Use CUDA autocast on CUDA devices and a no-op context manager on CPU (enables clean CPU unit tests)."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def _deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def read_checkpoint_meta(ckpt_path: Optional[Path]) -> Dict[str, Any]:
    """Read only the lightweight `meta` dictionary from a trained delta checkpoint without mutating models."""
    if ckpt_path is None:
        return {}
    resolved = Path(ckpt_path).resolve()
    if not resolved.is_file():
        return {}
    try:
        payload = torch.load(resolved, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        payload = torch.load(resolved, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get("meta"), dict):
        return copy.deepcopy(payload["meta"])
    return {}


def resolve_inference_config(
    trained_ckpt: Optional[Path],
    config_path: Optional[Path],
    default_config_path: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Resolve effective inference config with automatic checkpoint-metadata recovery.

    Precedence: `default_config_path` <- `trained_ckpt['meta']['config']` <- explicit `config_path`.
    Prevents silent fallback (e.g., `elapsed_max_norm=0.0` unbounded) when `--config` is omitted.
    """
    default_cfg: Dict[str, Any] = {}
    if Path(default_config_path).is_file():
        default_cfg = yaml.safe_load(Path(default_config_path).read_text(encoding="utf-8")) or {}

    ckpt_meta = read_checkpoint_meta(trained_ckpt)
    ckpt_cfg = ckpt_meta.get("config") if isinstance(ckpt_meta.get("config"), dict) else {}
    merged = _deep_merge_dict(default_cfg, ckpt_cfg)

    if config_path is not None:
        explicit_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        if "config" in explicit_cfg and isinstance(explicit_cfg["config"], dict):
            explicit_cfg = explicit_cfg["config"]
        ckpt_norm = (ckpt_cfg.get("model") or {}).get("elapsed_max_norm")
        exp_norm = (explicit_cfg.get("model") or {}).get("elapsed_max_norm")
        if ckpt_norm is not None and exp_norm is not None and float(ckpt_norm) != float(exp_norm):
            print(
                f"[WARN] Explicit config elapsed_max_norm={exp_norm} overrides checkpoint meta "
                f"elapsed_max_norm={ckpt_norm} ({trained_ckpt}).",
                flush=True,
            )
        merged = _deep_merge_dict(merged, explicit_cfg)
    return merged, ckpt_meta

ETUDE_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_VLACT_ROOT = ETUDE_ROOT / "third_party/VLAct"
DEFAULT_CKPT_DIR = ETUDE_ROOT / "checkpoints/vla/starvla/VLAct_Qwen3PI_Robotwin_Finetune"
DEFAULT_BASE_VLM_DIR = ETUDE_ROOT / "checkpoints/vlm/Qwen3-VL-4B-Instruct"
DEFAULT_EXPERT_CONFIG = ETUDE_ROOT / "configs/qwen3_0.6b_config.json"


def ensure_vlact_importable(vlact_root: Path = DEFAULT_VLACT_ROOT) -> None:
    vlact_str = str(Path(vlact_root).resolve())
    if vlact_str not in sys.path:
        sys.path.insert(0, vlact_str)
    from starVLA.training.trainer_utils.overwatch import PureOverwatch

    if not hasattr(PureOverwatch, "log"):
        PureOverwatch.log = lambda self, msg, *args, **kwargs: self.warning(msg, *args, **kwargs)


class MaskedCrossAttention(nn.Module):
    """Drop-in replacement for `QwenPI_v4.CrossAttention` supporting `key_padding_mask`.

    Shares the exact `q_proj`, `k_proj`, `v_proj`, `o_proj` submodules so pretrained `state_dict`
    keys remain 100% identical.
    """

    def __init__(self, orig: nn.Module) -> None:
        super().__init__()
        self.num_heads = int(orig.num_heads)
        self.num_kv_heads = int(orig.num_kv_heads)
        self.head_dim = int(orig.head_dim)
        self.q_proj = orig.q_proj
        self.k_proj = orig.k_proj
        self.v_proj = orig.v_proj
        self.o_proj = orig.o_proj

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, t_q, _ = query.shape
        t_kv = key_value.shape[1]

        q = self.q_proj(query).view(bsz, t_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(bsz, t_kv, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(bsz, t_kv, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        attn_mask = None
        if key_padding_mask is not None:
            # PyTorch SDPA bool mask: True = participate in attention, False = masked out.
            attn_mask = key_padding_mask[:, None, None, :].to(device=q.device, dtype=torch.bool)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, t_q, -1)
        return self.o_proj(out)


def patch_expert_masked_cross_attention(qwen_pi_model: nn.Module) -> None:
    """Upgrade every Action Expert layer's `cross_attn` to support `key_padding_mask` in-place."""
    for layer in qwen_pi_model.expert_layers:
        if not isinstance(layer.cross_attn, MaskedCrossAttention):
            layer.cross_attn = MaskedCrossAttention(layer.cross_attn)


def expert_forward_masked(
    qwen_pi_model: nn.Module,
    noisy_actions: torch.Tensor,
    prefix_hidden: torch.Tensor,
    time_cond: torch.Tensor,
    prefix_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run `QwenPI_v4`'s 28-layer Qwen3-0.6B Action Expert with `key_padding_mask` on Cross-Attention."""
    bsz, t_act, _ = noisy_actions.shape
    x = qwen_pi_model.action_in_proj(noisy_actions)
    pos_ids = torch.arange(t_act, device=x.device, dtype=torch.long)
    x = x + qwen_pi_model.action_pos_embed(pos_ids).unsqueeze(0)

    position_ids = pos_ids.unsqueeze(0).expand(bsz, -1)
    position_embeddings = qwen_pi_model.rotary_emb(x, position_ids)

    for layer in qwen_pi_model.expert_layers:
        normed = layer.input_layernorm(x, time_cond)
        attn_out = layer.self_attn(
            hidden_states=normed,
            position_embeddings=position_embeddings,
            attention_mask=None,
        )
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]
        x = x + attn_out

        cross_in = layer.cross_attn_norm(x, time_cond)
        if isinstance(layer.cross_attn, MaskedCrossAttention):
            x = x + layer.cross_attn(cross_in, prefix_hidden, key_padding_mask=prefix_mask)
        else:
            x = x + layer.cross_attn(cross_in, prefix_hidden)

        x = x + layer.mlp(layer.post_attention_layernorm(x, time_cond))

    x = qwen_pi_model.expert_final_norm(x, time_cond)
    return qwen_pi_model.action_out_proj(x)


def untie_and_init_routing_tokens(
    vlm_model: nn.Module,
    routing_token_ids: Sequence[int] = (THINK_START_TOKEN_ID, THINK_END_TOKEN_ID, ACTION_START_TOKEN_ID),
    init_action_start_from_mean: bool = True,
) -> None:
    """Untie `lm_head` from `embed_tokens` and initialize unused `<|action_start|>` slot cleanly."""
    vlm_model.config.tie_word_embeddings = False
    if hasattr(vlm_model.config, "text_config"):
        vlm_model.config.text_config.tie_word_embeddings = False

    embed_w = vlm_model.get_input_embeddings().weight
    lm_head = vlm_model.lm_head
    if lm_head.weight.data_ptr() == embed_w.data_ptr():
        lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

    if init_action_start_from_mean:
        with torch.no_grad():
            # Compute well-conditioned reference vector from native Qwen3 vocab rows
            ref_in = embed_w[:151669].float().mean(dim=0).to(dtype=embed_w.dtype)
            ref_out = lm_head.weight[:151669].float().mean(dim=0).to(dtype=lm_head.weight.dtype)
            if ACTION_START_TOKEN_ID < embed_w.shape[0]:
                embed_w[ACTION_START_TOKEN_ID].copy_(ref_in)
            if ACTION_START_TOKEN_ID < lm_head.weight.shape[0]:
                lm_head.weight[ACTION_START_TOKEN_ID].copy_(ref_out)


def enable_partial_embedding_rows_grad(
    vlm_model: nn.Module,
    trainable_row_ids: Sequence[int] = (THINK_START_TOKEN_ID, THINK_END_TOKEN_ID, ACTION_START_TOKEN_ID),
) -> Any:
    """Keep all regular vocab `embed_tokens` frozen while letting ONLY routing token rows learn."""
    embed_w = vlm_model.get_input_embeddings().weight
    embed_w.requires_grad = True
    row_mask = torch.zeros(embed_w.shape[0], 1, dtype=torch.bool)
    for rid in trainable_row_ids:
        if 0 <= int(rid) < embed_w.shape[0]:
            row_mask[int(rid), 0] = True

    def _mask_grad(grad: torch.Tensor) -> torch.Tensor:
        return grad * row_mask.to(device=grad.device, dtype=grad.dtype)

    return embed_w.register_hook(_mask_grad)


def load_base_qwen_pi_v4(
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    base_vlm_dir: Path = DEFAULT_BASE_VLM_DIR,
    expert_config_json: Path = DEFAULT_EXPERT_CONFIG,
    vlact_root: Path = DEFAULT_VLACT_ROOT,
    enable_gradient_checkpointing: bool = True,
    attn_implementation: Optional[str] = None,
) -> Tuple[nn.Module, Any]:
    """Instantiate `Qwen_PI_v4`, load `VLAct_Qwen3PI_Robotwin_Finetune` strictly, and patch masked Cross-Attn."""
    ensure_vlact_importable(vlact_root)
    import starVLA.model.framework.QwenPI_v4 as qpi_mod
    import starVLA.model.modules.vlm.QWen3 as qwen3_mod
    from starVLA.model.framework.QwenPI_v4 import Qwen_PI_v4

    ckpt_dir = Path(ckpt_dir).resolve()
    cfg = OmegaConf.load(ckpt_dir / "config.yaml")
    cfg.framework.qwenvl.base_vlm = str(Path(base_vlm_dir).resolve())
    cfg.framework.action_model.expert_model_path = str(Path(expert_config_json).resolve())
    # Keep third_party QWen3.__init__ from invoking uninitialized accelerate logger;
    # we configure gradient checkpointing cleanly via `configure_vlm_gradient_checkpointing()` below.
    cfg.trainer.enable_gradient_checkpointing = False

    if attn_implementation is None:
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except Exception:
            attn_impl = "sdpa"
    else:
        attn_impl = str(attn_implementation)

    orig_expert_load = qpi_mod.AutoModelForCausalLM.from_pretrained
    orig_vlm_load = qwen3_mod.Qwen3VLForConditionalGeneration.from_pretrained

    def _load_expert(path, *args, **kwargs):
        if str(path).endswith(".json"):
            c = AutoConfig.from_pretrained(path)
            return AutoModelForCausalLM.from_config(c, dtype=kwargs.get("dtype", torch.bfloat16))
        return orig_expert_load(path, *args, **kwargs)

    def _load_vlm(path, *args, **kwargs):
        kwargs["attn_implementation"] = attn_impl
        return orig_vlm_load(path, *args, **kwargs)

    qpi_mod.AutoModelForCausalLM.from_pretrained = _load_expert
    qwen3_mod.Qwen3VLForConditionalGeneration.from_pretrained = _load_vlm
    try:
        model = Qwen_PI_v4(cfg)
    finally:
        qpi_mod.AutoModelForCausalLM.from_pretrained = orig_expert_load
        qwen3_mod.Qwen3VLForConditionalGeneration.from_pretrained = orig_vlm_load

    ckpt_files = sorted((ckpt_dir / "checkpoints").glob("*.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No .pt checkpoint found in {ckpt_dir / 'checkpoints'}")
    try:
        sd = torch.load(ckpt_files[-1], map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        sd = torch.load(ckpt_files[-1], map_location="cpu", weights_only=False)
    ckpt_vocab = int(sd["qwen_vl_interface.model.lm_head.weight"].shape[0])
    curr_vocab = int(model.qwen_vl_interface.model.lm_head.weight.shape[0])
    if ckpt_vocab != curr_vocab:
        model.qwen_vl_interface.model.resize_token_embeddings(ckpt_vocab, mean_resizing=False)

    model.load_state_dict(sd, strict=True)
    del sd

    patch_expert_masked_cross_attention(model)
    configure_vlm_gradient_checkpointing(model, enabled=bool(enable_gradient_checkpointing))
    return model, cfg


def _set_vlm_use_cache(vlm: nn.Module, use_cache: bool) -> None:
    """Consistently toggle `use_cache` across PEFT wrapper, base VLM config, and nested `text_config`."""
    candidates = [vlm]
    if hasattr(vlm, "get_base_model"):
        try:
            candidates.append(vlm.get_base_model())
        except Exception:
            pass
    for mod in candidates:
        cfg = getattr(mod, "config", None)
        if cfg is not None:
            cfg.use_cache = bool(use_cache)
            if hasattr(cfg, "text_config") and cfg.text_config is not None:
                cfg.text_config.use_cache = bool(use_cache)


def configure_vlm_gradient_checkpointing(
    qwen_pi_model: nn.Module,
    enabled: bool = True,
) -> bool:
    """Cleanly configure VLM gradient checkpointing (`use_reentrant=False`) and `use_cache` flag.

    - During training (`enabled=True`): enables non-reentrant gradient checkpointing on the VLM,
      sets `use_cache=False` (preventing KV-cache/checkpointing conflicts), and calls
      `enable_input_require_grads()` when `embed_tokens` is frozen (e.g., `pure_distillation`)
      so LoRA gradients flow reliably through checkpointed layers.
    - During inference (`enabled=False`): disables gradient checkpointing and restores `use_cache=True`.
    """
    vlm = qwen_pi_model.qwen_vl_interface.model
    base_vlm = vlm.get_base_model() if hasattr(vlm, "get_base_model") else vlm

    if enabled:
        _set_vlm_use_cache(vlm, False)
        if hasattr(vlm, "gradient_checkpointing_enable"):
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(base_vlm, "gradient_checkpointing_enable"):
            base_vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Ensure checkpointed decoder layers receive inputs with requires_grad=True even if embed_tokens is frozen
        embed_w = base_vlm.get_input_embeddings().weight
        if (not embed_w.requires_grad) and hasattr(base_vlm, "enable_input_require_grads"):
            base_vlm.enable_input_require_grads()
        return True

    if hasattr(vlm, "gradient_checkpointing_disable"):
        vlm.gradient_checkpointing_disable()
    elif hasattr(base_vlm, "gradient_checkpointing_disable"):
        base_vlm.gradient_checkpointing_disable()
    _set_vlm_use_cache(vlm, True)
    return False


def apply_route_b_lora(
    qwen_pi_model: nn.Module,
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
    freeze_action_expert: bool = False,
    freeze_action_expert_body: bool = False,
    enable_gradient_checkpointing: Optional[bool] = None,
) -> Dict[str, Any]:
    """Configure Route B trainable modules cleanly on top of loaded `Qwen_PI_v4`.

    - Vision encoder: frozen (preserves clean pretrained visual features).
    - VLM LLM layers: LoRA adapters on linear projections (excludes vision tower).
    - `lm_head`: explicitly untied from `embed_tokens` and fully trainable when `unfreeze_lm_head=True`.
    - `embed_tokens`: frozen except the 3 routing token rows (`<think>`, `</think>`, `<|action_start|>`).
    - Action Expert (`prefix_proj`, `action_in_proj`, `action_out_proj`, `time_mlp`, `action_pos_embed`,
      `expert_layers`, `expert_final_norm`): frozen during Stage 3.1 warmup, trainable during Stage 3.2.
    """
    from peft import LoraConfig, get_peft_model

    vlm = qwen_pi_model.qwen_vl_interface.model
    untie_and_init_routing_tokens(vlm, init_action_start_from_mean=True)

    # Freeze entire VLM first before attaching LoRA
    for p in vlm.parameters():
        p.requires_grad = False

    # Target ONLY language_model decoder layers (regex excludes visual encoder projections)
    target_regex = r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(" + "|".join(target_modules) + r")$"
    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        bias="none",
        target_modules=target_regex,
    )
    peft_vlm = get_peft_model(vlm, lora_cfg)
    qwen_pi_model.qwen_vl_interface.model = peft_vlm

    # Explicitly enforce vision tower freeze
    if freeze_vision_encoder:
        for name, p in peft_vlm.named_parameters():
            if "visual" in name:
                p.requires_grad = False

    # Unfreeze untied lm_head on base model
    base_vlm = peft_vlm.get_base_model() if hasattr(peft_vlm, "get_base_model") else peft_vlm
    if unfreeze_lm_head:
        base_vlm.lm_head.weight.requires_grad = True

    embed_hook = None
    if train_routing_embed_rows:
        embed_hook = enable_partial_embedding_rows_grad(base_vlm)

    # Action expert trainability
    expert_body_modules = [
        qwen_pi_model.action_in_proj,
        qwen_pi_model.action_out_proj,
        qwen_pi_model.time_mlp,
        qwen_pi_model.action_pos_embed,
        qwen_pi_model.expert_layers,
        qwen_pi_model.expert_final_norm,
    ]
    for p in qwen_pi_model.prefix_proj.parameters():
        p.requires_grad = not freeze_action_expert
    for mod in expert_body_modules:
        for p in mod.parameters():
            p.requires_grad = (not freeze_action_expert) and (not freeze_action_expert_body)

    if enable_gradient_checkpointing is not None:
        configure_vlm_gradient_checkpointing(qwen_pi_model, enabled=bool(enable_gradient_checkpointing))

    return {
        "embed_hook": embed_hook,
        "lora_config": lora_cfg,
        "param_summary": summarize_trainable_params(qwen_pi_model),
    }


def summarize_trainable_params(model: nn.Module) -> Dict[str, Any]:
    total = 0
    trainable = 0
    by_group: Dict[str, int] = {
        "lora": 0,
        "expert_lora": 0,
        "router": 0,
        "lm_head": 0,
        "embed_routing": 0,
        "action_expert": 0,
        "other": 0,
    }
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if not p.requires_grad:
            continue
        trainable += n
        if name.startswith("router.") or ".router." in name:
            by_group["router"] += n
        elif ("lora_" in name) and any(
            k in name for k in ("expert_layers", "prefix_proj", "action_in_proj", "action_out_proj")
        ):
            by_group["expert_lora"] += n
        elif "lora_" in name:
            by_group["lora"] += n
        elif "lm_head" in name:
            by_group["lm_head"] += n
        elif "embed_tokens" in name:
            by_group["embed_routing"] += 3 * p.shape[-1]  # effective trainable rows
        elif any(k in name for k in ("expert_", "prefix_proj", "action_in_proj", "action_out_proj", "time_mlp", "action_pos_embed", "think_elapsed")):
            by_group["action_expert"] += n
        else:
            by_group["other"] += n
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100.0 * trainable / max(total, 1), 3),
        "by_group": by_group,
    }


def build_route_b_param_groups(
    model: nn.Module,
    lr_lora: float = 5e-5,
    lr_lm_head: float = 1e-4,
    lr_embed: float = 5e-5,
    lr_action_expert: float = 3e-5,
    lr_think_elapsed: float = 1e-4,
    lr_expert_lora: Optional[float] = None,
    lr_router: float = 1e-4,
    weight_decay: float = 1e-4,
) -> List[Dict[str, Any]]:
    """Build cleanly separated optimizer parameter groups with differential learning rates."""
    buckets: Dict[str, List[nn.Parameter]] = {
        "lora": [],
        "expert_lora": [],
        "router": [],
        "lm_head": [],
        "embed_routing": [],
        "think_elapsed": [],
        "action_expert": [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("router.") or ".router." in name:
            buckets["router"].append(p)
        elif ("lora_" in name) and any(
            k in name for k in ("expert_layers", "prefix_proj", "action_in_proj", "action_out_proj")
        ):
            buckets["expert_lora"].append(p)
        elif "lora_" in name:
            buckets["lora"].append(p)
        elif "lm_head" in name:
            buckets["lm_head"].append(p)
        elif "embed_tokens" in name:
            buckets["embed_routing"].append(p)
        elif "think_elapsed" in name:
            buckets["think_elapsed"].append(p)
        else:
            buckets["action_expert"].append(p)

    eff_exp_lora_lr = float(lr_action_expert if lr_expert_lora is None else lr_expert_lora)
    lr_map = {
        "lora": float(lr_lora),
        "expert_lora": eff_exp_lora_lr,
        "router": float(lr_router),
        "lm_head": float(lr_lm_head),
        "embed_routing": float(lr_embed),
        "think_elapsed": float(lr_think_elapsed),
        "action_expert": float(lr_action_expert),
    }
    groups: List[Dict[str, Any]] = []
    for k, params in buckets.items():
        if params:
            wd = 0.0 if k in ("embed_routing", "lm_head") else float(weight_decay)
            groups.append({"name": k, "params": params, "lr": lr_map[k], "weight_decay": wd})
    return groups


def preinit_adamw_state(optimizer: torch.optim.Optimizer) -> None:
    """Eagerly allocate AdamW's zero-initialized `exp_avg`/`exp_avg_sq`/`step` buffers.

    Mathematically identical to PyTorch AdamW's lazy step-1 allocation, so the process immediately
    claims its true steady-state optimizer VRAM at startup instead of waiting for step 1 to finish.
    """
    is_fused = bool(optimizer.defaults.get("fused", False))
    for group in optimizer.param_groups:
        g_fused = bool(group.get("fused", is_fused))
        for p in group["params"]:
            if not p.requires_grad:
                continue
            st = optimizer.state[p]
            if len(st) == 0:
                st["step"] = (
                    torch.zeros((), dtype=torch.float32, device=p.device)
                    if (g_fused and p.is_cuda)
                    else torch.tensor(0.0, dtype=torch.float32)
                )
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)


def save_trainable_checkpoint(
    model: nn.Module,
    save_path: Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save ONLY trainable + routing-critical weights (LoRA, router, untied lm_head, embed_tokens, Action Expert, think_elapsed)."""
    save_path = Path(save_path).resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.requires_grad or any(
            key in name
            for key in (
                "lora_",
                "router.",
                "lm_head",
                "embed_tokens",
                "expert_",
                "prefix_proj",
                "action_in_proj",
                "action_out_proj",
                "time_mlp",
                "action_pos_embed",
                "think_elapsed",
            )
        ):
            state[name] = p.detach().cpu()
    payload = {"state_dict": state, "meta": extra_meta or {}}
    tmp = save_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(save_path)


def load_trainable_checkpoint(
    model: nn.Module,
    ckpt_path: Path,
    strict_keys: bool = False,
) -> Dict[str, Any]:
    """Load a Stage 3.1 warmup or Stage 3.2 trained delta checkpoint into an initialized model."""
    resolved = Path(ckpt_path).resolve()
    try:
        payload = torch.load(resolved, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        payload = torch.load(resolved, map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    res = model.load_state_dict(sd, strict=strict_keys)
    return {
        "loaded_keys": len(sd),
        "missing_keys_count": len(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "meta": payload.get("meta", {}) if isinstance(payload, dict) else {},
    }
