"""Variant 3 Trainer: Persistent `<think>` (trigger + 3 extra chunks) + Action Expert `Δt` Conditioning."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from etude.vla_train.just_causal.common.backbone import (
    DEFAULT_BASE_VLM_DIR,
    DEFAULT_CKPT_DIR,
    DEFAULT_EXPERT_CONFIG,
    DEFAULT_VLACT_ROOT,
    apply_route_b_lora,
    load_base_qwen_pi_v4,
    load_trainable_checkpoint,
)
from etude.vla_train.just_causal.common.trainer_base import run_variant_training
from .model import PersistentCausalVLA

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def train_persistent_think(
    *,
    manifest_path: Path,
    output_dir: Path,
    warmup_ckpt: Optional[Path] = None,
    vqa_jsonl: Optional[Path] = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    base_vlm_dir: Path = DEFAULT_BASE_VLM_DIR,
    expert_config: Path = DEFAULT_EXPERT_CONFIG,
    vlact_root: Path = DEFAULT_VLACT_ROOT,
    device: str = "cuda:0",
    attn_implementation: Optional[str] = None,
    max_steps_override: Optional[int] = None,
) -> Path:
    cfg: Dict[str, Any] = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if max_steps_override is not None:
        cfg.setdefault("train", {})["max_steps"] = int(max_steps_override)

    m_cfg = cfg.get("model", {})
    grad_ckpt = bool(m_cfg.get("gradient_checkpointing", True))
    qpi, _ = load_base_qwen_pi_v4(
        ckpt_dir=ckpt_dir,
        base_vlm_dir=base_vlm_dir,
        expert_config_json=expert_config,
        vlact_root=vlact_root,
        enable_gradient_checkpointing=grad_ckpt,
        attn_implementation=attn_implementation,
    )
    apply_route_b_lora(
        qpi,
        lora_r=int(m_cfg.get("lora_r", 32)),
        lora_alpha=int(m_cfg.get("lora_alpha", 64)),
        lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
        unfreeze_lm_head=True,
        train_routing_embed_rows=True,
        freeze_vision_encoder=bool(m_cfg.get("freeze_vision_encoder", True)),
        freeze_action_expert=bool(m_cfg.get("freeze_action_expert", False)),
        freeze_action_expert_body=bool(m_cfg.get("freeze_action_expert_body", False)),
        enable_gradient_checkpointing=grad_ckpt,
    )
    if warmup_ckpt is not None and Path(warmup_ckpt).is_file():
        info = load_trainable_checkpoint(qpi, warmup_ckpt, strict_keys=False)
        print(f"[persistent_think] Loaded Stage 3.1 warmup ckpt: {info}", flush=True)

    model = PersistentCausalVLA(
        qpi,
        ntp_loss_weight=float(m_cfg.get("ntp_loss_weight", 0.5)),
        elapsed_max_norm=float(m_cfg.get("elapsed_max_norm", 0.0)),
        freeze_think_elapsed=bool(m_cfg.get("freeze_think_elapsed", False)),
    )
    return run_variant_training(
        variant_name="persistent_think",
        model=model,
        processor=qpi.qwen_vl_interface.processor,
        cfg=cfg,
        manifest_path=manifest_path,
        output_dir=output_dir,
        vqa_jsonl=vqa_jsonl,
        device_str=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Variant 3: Persistent <think> (trigger + 3 extra chunks + Δt).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-ckpt", type=Path, default=None)
    parser.add_argument("--vqa-jsonl", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--base-vlm", type=Path, default=DEFAULT_BASE_VLM_DIR)
    parser.add_argument("--expert-config", type=Path, default=DEFAULT_EXPERT_CONFIG)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--attn-impl", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    train_persistent_think(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        warmup_ckpt=args.warmup_ckpt,
        vqa_jsonl=args.vqa_jsonl,
        config_path=args.config,
        ckpt_dir=args.ckpt_dir,
        base_vlm_dir=args.base_vlm,
        expert_config=args.expert_config,
        device=args.device,
        attn_implementation=args.attn_impl,
        max_steps_override=args.max_steps,
    )


if __name__ == "__main__":
    main()
