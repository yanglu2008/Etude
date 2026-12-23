"""Variant 4 Trainer (`dual_mode`): Isolated Rescue LoRA + ProprioTriggerRouter + FPR<=3% calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader
import yaml

from etude.vla_train.just_causal.common.backbone import (
    DEFAULT_BASE_VLM_DIR,
    DEFAULT_CKPT_DIR,
    DEFAULT_EXPERT_CONFIG,
    DEFAULT_VLACT_ROOT,
    configure_vlm_gradient_checkpointing,
    device_autocast,
    load_base_qwen_pi_v4,
    load_trainable_checkpoint,
)
from etude.vla_train.just_causal.common.dataset import CausalBatchCollator, CausalVLADataset
from etude.vla_train.just_causal.common.tokens import resolve_vlact_checkpoint_profile
from etude.vla_train.just_causal.common.trainer_base import _to_device, run_variant_training
from .expert_lora import apply_dual_mode_vlm_lora, attach_rescue_expert_lora
from .model import DualModeCausalVLA
from .router import calibrate_router_threshold

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


@torch.inference_mode()
def calibrate_dual_mode_router(
    *,
    model: DualModeCausalVLA,
    processor: Any,
    manifest_path: Path,
    cfg: Dict[str, Any],
    device: torch.device,
    max_batches: int = 128,
) -> Dict[str, Any]:
    """Run validation pass over `ProprioTriggerRouter` and calibrate `think_threshold` for `FPR <= target_max_fpr`."""
    d_cfg = cfg.get("data", {})
    inf_cfg = cfg.get("inference", {})
    val_ds = CausalVLADataset(
        manifest_path=manifest_path,
        split="val",
        mode="dual_mode",
        action_horizon=int(d_cfg.get("action_horizon", 32)),
        trigger_window=int(d_cfg.get("trigger_window", 16)),
        persist_extra_chunks=int(d_cfg.get("persist_extra_chunks", 2)),
        use_descriptive_think=bool(d_cfg.get("use_descriptive_think", False)),
        dedup_rescue_motion_thresh=float(d_cfg.get("dedup_rescue_motion_thresh", 0.0)),
        dedup_rescue_grip_thresh=float(d_cfg.get("dedup_rescue_grip_thresh", 0.08)),
        prev_qpos_stride=int(d_cfg.get("prev_qpos_stride", 16)),
        trim_rescue_tail=bool(d_cfg.get("trim_rescue_tail", True)),
        cot_prompt=str(d_cfg.get("cot_prompt")) if d_cfg.get("cot_prompt") else None,
        control_frequency=d_cfg.get("control_frequency"),
    )
    if len(val_ds) == 0:
        return calibrate_router_threshold(
            [],
            [],
            target_max_fpr=float(inf_cfg.get("target_max_fpr", 0.03)),
            min_threshold=float(inf_cfg.get("min_calibrated_threshold", 0.35)),
            max_threshold=float(inf_cfg.get("max_calibrated_threshold", 0.95)),
        )

    collator = CausalBatchCollator(processor=processor, mode="dual_mode")
    loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=collator)

    was_training = model.training
    model.eval()
    pos_probs: List[float] = []
    neg_probs: List[float] = []

    for bi, batch in enumerate(loader):
        if bi >= int(max_batches):
            break
        b_dev = _to_device(batch, device)
        with device_autocast(device, torch.bfloat16):
            _, h_mean, h_last = model.extract_base_vlm_features(
                user_input_ids=b_dev["user_input_ids"],
                user_attention_mask=b_dev["user_attention_mask"],
                pixel_values=b_dev.get("pixel_values"),
                image_grid_thw=b_dev.get("image_grid_thw"),
            )
            r_out = model.router(
                h_mean,
                h_last,
                qpos=b_dev.get("qpos"),
                prev_qpos=b_dev.get("prev_qpos"),
                has_qpos=b_dev.get("has_qpos"),
            )
        probs = r_out["trigger_prob"].float().cpu().tolist()
        lbls = b_dev["router_trigger_label"].float().cpu().tolist()
        for p, y in zip(probs, lbls):
            if y > 0.5:
                pos_probs.append(float(p))
            elif y >= 0.0:
                neg_probs.append(float(p))

    if was_training:
        model.train()

    return calibrate_router_threshold(
        pos_probs,
        neg_probs,
        target_max_fpr=float(inf_cfg.get("target_max_fpr", 0.03)),
        min_threshold=float(inf_cfg.get("min_calibrated_threshold", 0.35)),
        max_threshold=float(inf_cfg.get("max_calibrated_threshold", 0.95)),
    )


def train_dual_mode(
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

    # Resolve swap-safe VLAct checkpoint profile into resolved config so train & eval match 100%
    profile = resolve_vlact_checkpoint_profile(ckpt_dir)
    cfg.setdefault("data", {}).setdefault("cot_prompt", profile.cot_prompt)
    if profile.control_frequency is not None:
        cfg["data"].setdefault("control_frequency", profile.control_frequency)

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
    apply_dual_mode_vlm_lora(
        qpi,
        lora_r=int(m_cfg.get("lora_r", 32)),
        lora_alpha=int(m_cfg.get("lora_alpha", 64)),
        lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
        unfreeze_lm_head=True,
        train_routing_embed_rows=True,
        freeze_vision_encoder=bool(m_cfg.get("freeze_vision_encoder", True)),
        enable_gradient_checkpointing=grad_ckpt,
    )
    attach_rescue_expert_lora(
        qpi,
        r=int(m_cfg.get("expert_lora_r", m_cfg.get("lora_r", 32))),
        alpha=int(m_cfg.get("expert_lora_alpha", m_cfg.get("lora_alpha", 64))),
        dropout=float(m_cfg.get("expert_lora_dropout", m_cfg.get("lora_dropout", 0.05))),
    )
    if warmup_ckpt is not None and Path(warmup_ckpt).is_file():
        info = load_trainable_checkpoint(qpi, warmup_ckpt, strict_keys=False)
        print(f"[dual_mode] Loaded Stage 3.1 warmup ckpt (VLM LoRA / lm_head only): {info}", flush=True)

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
    final_ckpt = run_variant_training(
        variant_name="dual_mode",
        model=model,
        processor=qpi.qwen_vl_interface.processor,
        cfg=cfg,
        manifest_path=manifest_path,
        output_dir=output_dir,
        vqa_jsonl=vqa_jsonl,
        device_str=device,
    )

    # Calibrate router threshold on validation set to enforce FPR <= target_max_fpr (default 3%)
    configure_vlm_gradient_checkpointing(qpi, enabled=False)
    cal = calibrate_dual_mode_router(
        model=model,
        processor=qpi.qwen_vl_interface.processor,
        manifest_path=manifest_path,
        cfg=cfg,
        device=torch.device(device),
    )
    cal_path = Path(output_dir).resolve() / "router_calibration.json"
    cal_path.write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[dual_mode] Calibrated router threshold -> {cal} ({cal_path})", flush=True)

    # Embed calibrated threshold directly into final checkpoint metadata for zero-arg inference restore
    payload = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    meta = payload.setdefault("meta", {})
    meta["calibrated_think_threshold"] = float(cal["threshold"])
    meta["router_calibration"] = cal
    tmp = final_ckpt.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(final_ckpt)
    return final_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Variant 4: Zero-Degradation Dual-Mode Isolated VLA.")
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

    train_dual_mode(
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
