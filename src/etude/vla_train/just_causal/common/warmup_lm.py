"""Stage 3.1 Route-B Language Head Wakeup Trainer (shared by `single_step_think` and `persistent_think`).

Freezes Vision Encoder AND Action Expert (0 action degradation), attaches LoRA to VLM LLM layers,
explicitly unties `lm_head` from `embed_tokens`, and wakes up fluent physical visual reasoning on
locally distilled VQA + counterfactual `<think>` warmup examples.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from .backbone import (
    DEFAULT_BASE_VLM_DIR,
    DEFAULT_CKPT_DIR,
    DEFAULT_EXPERT_CONFIG,
    DEFAULT_VLACT_ROOT,
    _set_vlm_use_cache,
    apply_route_b_lora,
    build_route_b_param_groups,
    configure_vlm_gradient_checkpointing,
    load_base_qwen_pi_v4,
    preinit_adamw_state,
    save_trainable_checkpoint,
)
from .dataset import LocalVQADataset, VQABatchCollator


@torch.inference_mode()
def run_generation_sanity_probe(
    model: torch.nn.Module,
    sample_item: Dict[str, Any],
    device: torch.device,
    max_new_tokens: int = 80,
) -> str:
    """Verify that `generate()` produces fluent physical English instead of garbled loops."""
    was_training = model.training
    vlm_iface = model.qwen_vl_interface
    vlm = vlm_iface.model
    prev_use_cache = getattr(getattr(vlm, "config", None), "use_cache", True)
    model.eval()
    _set_vlm_use_cache(vlm, True)
    processor = vlm_iface.processor
    content = [{"type": "image", "image": im} for im in sample_item["images"]]
    content.append({"type": "text", "text": sample_item["prompt"]})
    msg = [{"role": "user", "content": content}]
    enc = processor.apply_chat_template(
        [msg],
        tokenize=True,
        padding=False,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    prompt_len = int(enc["input_ids"].shape[1])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_ids = vlm.generate(
            **enc,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            use_cache=True,
        )
    text = processor.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=False).strip()
    _set_vlm_use_cache(vlm, bool(prev_use_cache))
    if was_training:
        model.train()
    return text


def run_stage31_warmup(
    *,
    vqa_jsonl: Path,
    output_dir: Path,
    think_manifest_path: Optional[Path] = None,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    base_vlm_dir: Path = DEFAULT_BASE_VLM_DIR,
    expert_config: Path = DEFAULT_EXPERT_CONFIG,
    vlact_root: Path = DEFAULT_VLACT_ROOT,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    batch_size: int = 4,
    grad_accum: int = 4,
    epochs: int = 2,
    max_steps: Optional[int] = None,
    lr_lora: float = 5e-5,
    lr_lm_head: float = 2e-4,
    lr_embed: float = 1e-4,
    warmup_ratio: float = 0.05,
    grad_clip: float = 1.0,
    log_every: int = 20,
    num_workers: int = 4,
    device_str: str = "cuda:0",
    attn_implementation: Optional[str] = None,
    gradient_checkpointing: bool = True,
    seed: int = 42,
) -> Path:
    torch.manual_seed(int(seed))
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)

    model, _ = load_base_qwen_pi_v4(
        ckpt_dir=ckpt_dir,
        base_vlm_dir=base_vlm_dir,
        expert_config_json=expert_config,
        vlact_root=vlact_root,
        enable_gradient_checkpointing=bool(gradient_checkpointing),
        attn_implementation=attn_implementation,
    )
    rb_info = apply_route_b_lora(
        model,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        unfreeze_lm_head=True,
        train_routing_embed_rows=True,
        freeze_vision_encoder=True,
        freeze_action_expert=True,  # Action Expert stays 100% frozen during Stage 3.1!
        enable_gradient_checkpointing=bool(gradient_checkpointing),
    )
    configure_vlm_gradient_checkpointing(model, enabled=bool(gradient_checkpointing))
    model = model.to(device=device, dtype=torch.bfloat16)
    print(f"[Stage 3.1 Warmup] Trainable params: {rb_info['param_summary']}", flush=True)

    param_groups = build_route_b_param_groups(
        model,
        lr_lora=lr_lora,
        lr_lm_head=lr_lm_head,
        lr_embed=lr_embed,
        lr_action_expert=0.0,
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    preinit_adamw_state(optimizer)

    dataset = LocalVQADataset(
        vqa_jsonl=vqa_jsonl,
        think_manifest_path=think_manifest_path,
        think_repeat=12,
        preload=False,
    )
    collator = VQABatchCollator(model.qwen_vl_interface.processor)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        collate_fn=collator,
        drop_last=True,
        pin_memory=True,
        persistent_workers=(int(num_workers) > 0),
    )
    steps_per_epoch = max(1, math.ceil(len(loader) / max(1, int(grad_accum))))
    total_steps = int(max_steps) if max_steps is not None else int(epochs) * steps_per_epoch

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * float(warmup_ratio))),
        num_training_steps=total_steps,
    )

    probe_sample = dataset[0]
    before_txt = run_generation_sanity_probe(model, probe_sample, device=device)
    print(f"[Stage 3.1 Probe BEFORE] {before_txt[:180]}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    micro_step = 0
    loss_acc = 0.0
    t0 = time.perf_counter()
    metrics_log: List[Dict[str, Any]] = []

    while opt_step < total_steps:
        for batch in loader:
            micro_step += 1
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.qwen_vl_interface.model(**batch_dev)
                loss = out.loss / float(grad_accum)
            loss.backward()
            loss_acc += float(out.loss.detach().item())

            if micro_step % int(grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in param_groups for p in g["params"]], max_norm=float(grad_clip)
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % int(log_every) == 0 or opt_step == 1 or opt_step == total_steps:
                    avg_loss = loss_acc / float(grad_accum)
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed = time.perf_counter() - t0
                    rec = {"step": opt_step, "vlm_loss": round(avg_loss, 4), "lr": lr_now, "elapsed_sec": round(elapsed, 1)}
                    metrics_log.append(rec)
                    print(
                        f"  [Stage 3.1] step={opt_step}/{total_steps} | vlm_loss={avg_loss:.4f} | lr={lr_now:.2e} | {elapsed:.1f}s",
                        flush=True,
                    )
                loss_acc = 0.0
                if opt_step >= total_steps:
                    break

    after_txt = run_generation_sanity_probe(model, probe_sample, device=device)
    print(f"[Stage 3.1 Probe AFTER ] {after_txt[:240]}", flush=True)

    ckpt_out = output_dir / "warmup_lm_ckpt.pt"
    save_trainable_checkpoint(
        model,
        ckpt_out,
        extra_meta={
            "stage": "stage31_lm_warmup",
            "lora_r": int(lora_r),
            "lora_alpha": int(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "total_steps": opt_step,
            "probe_before": before_txt,
            "probe_after": after_txt,
        },
    )
    (output_dir / "warmup_metrics.json").write_text(
        json.dumps(
            {
                "total_steps": opt_step,
                "probe_before": before_txt,
                "probe_after": after_txt,
                "history": metrics_log,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[Stage 3.1 DONE] Saved reusable warmup checkpoint -> {ckpt_out}", flush=True)
    return ckpt_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.1 Route-B Language Head Wakeup (LoRA + untied lm_head).")
    parser.add_argument("--vqa-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--think-manifest", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--base-vlm", type=Path, default=DEFAULT_BASE_VLM_DIR)
    parser.add_argument("--expert-config", type=Path, default=DEFAULT_EXPERT_CONFIG)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr-lora", type=float, default=5e-5)
    parser.add_argument("--lr-lm-head", type=float, default=2e-4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--attn-impl", type=str, default=None)
    parser.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing", default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_stage31_warmup(
        vqa_jsonl=args.vqa_jsonl,
        output_dir=args.output_dir,
        think_manifest_path=args.think_manifest,
        ckpt_dir=args.ckpt_dir,
        base_vlm_dir=args.base_vlm,
        expert_config=args.expert_config,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr_lora=args.lr_lora,
        lr_lm_head=args.lr_lm_head,
        device_str=args.device,
        attn_implementation=args.attn_impl,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
