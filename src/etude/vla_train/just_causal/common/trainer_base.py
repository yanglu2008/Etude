"""Shared Stage 3.2 training loop for all `just_causal` variants (single-GPU or multi-GPU via Accelerate)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader, Subset
from transformers import get_cosine_schedule_with_warmup

from .backbone import (
    build_route_b_param_groups,
    configure_vlm_gradient_checkpointing,
    device_autocast,
    preinit_adamw_state,
    save_trainable_checkpoint,
    summarize_trainable_params,
)
from .dataset import CausalBatchCollator, CausalVLADataset, LocalVQADataset, VQABatchCollator, _LRUEpisodeCache


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


def _cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _build_stratified_val_subset(
    val_ds: CausalVLADataset,
    max_samples: int = 256,
    seed: int = 42,
) -> Subset:
    """Build a deterministic stratified validation subset covering all tasks, sources, and sample types.

    Prevents `shuffle=False` + `max_batches` from evaluating only the first 1–2 sorted validation episodes.
    """
    n = len(val_ds)
    if n <= int(max_samples):
        return Subset(val_ds, list(range(n)))

    rng = random.Random(int(seed))
    buckets: Dict[tuple, List[int]] = {}
    for idx, row in enumerate(val_ds.index):
        ep = val_ds.episodes[row["ep_idx"]]
        key = (str(ep.get("task_name", "")), bool(row["is_rescue"]), str(row["sample_type"]))
        buckets.setdefault(key, []).append(idx)

    chosen: List[int] = []
    keys = sorted(buckets.keys())
    per_bucket = max(1, int(max_samples) // max(len(keys), 1))
    leftovers: List[int] = []
    for k in keys:
        idxs = list(buckets[k])
        rng.shuffle(idxs)
        take = min(len(idxs), per_bucket)
        chosen.extend(idxs[:take])
        leftovers.extend(idxs[take:])

    if len(chosen) < int(max_samples) and leftovers:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: int(max_samples) - len(chosen)])

    chosen.sort()
    return Subset(val_ds, chosen)


@torch.inference_mode()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: Optional[DataLoader],
    device: torch.device,
    max_batches: int = 64,
) -> Dict[str, float]:
    if val_loader is None or len(val_loader) == 0:
        return {}
    was_training = model.training
    model.eval()
    sums: Dict[str, float] = {}
    counts: Dict[str, float] = {}
    for bi, batch in enumerate(val_loader):
        if bi >= int(max_batches):
            break
        batch_dev = _to_device(batch, device)
        with device_autocast(device, torch.bfloat16):
            out = model(batch_dev)
        for k in ("total_loss", "action_loss", "ntp_loss", "router_loss"):
            if k in out and isinstance(out[k], torch.Tensor):
                sums[k] = sums.get(k, 0.0) + float(out[k].item())
                counts[k] = counts.get(k, 0.0) + 1.0
        for mk, mv in (out.get("routing_counts") or {}).items():
            sums[mk] = sums.get(mk, 0.0) + float(mv)
    if was_training:
        model.train()

    res: Dict[str, float] = {}
    for k in ("total_loss", "action_loss", "ntp_loss", "router_loss"):
        if counts.get(k, 0.0) > 0:
            res[f"val_{k}"] = round(sums[k] / counts[k], 5)
    trig_n = sums.get("trigger_total", 0.0)
    norm_n = sums.get("normal_total", 0.0)
    cont_n = sums.get("continue_total", 0.0)
    if trig_n > 0:
        res["val_think_recall"] = round(sums.get("trigger_correct", 0.0) / trig_n, 4)
        res["val_trigger_n"] = int(trig_n)
    if norm_n > 0:
        res["val_normal_fpr"] = round(sums.get("normal_false_think", 0.0) / norm_n, 4)
        res["val_normal_n"] = int(norm_n)
    if cont_n > 0:
        res["val_continue_acc"] = round(sums.get("continue_correct", 0.0) / cont_n, 4)
    return res


def run_variant_training(
    *,
    variant_name: str,
    model: torch.nn.Module,
    processor: Any,
    cfg: Dict[str, Any],
    manifest_path: Path,
    output_dir: Path,
    vqa_jsonl: Optional[Path] = None,
    device_str: str = "cuda:0",
) -> Path:
    """Execute Stage 3.2 training with identical optimization, logging, and checkpointing across variants."""
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    output_dir = Path(output_dir).resolve()
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    grad_ckpt = bool(cfg.get("model", {}).get("gradient_checkpointing", True))
    if hasattr(model, "qwen_pi"):
        configure_vlm_gradient_checkpointing(model.qwen_pi, enabled=grad_ckpt)
    target_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=target_dtype)

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    mode = str(cfg["mode"])

    max_steps = int(train_cfg.get("max_steps", 2000))
    warmup_steps = int(train_cfg.get("warmup_steps", max(10, int(max_steps * 0.05))))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    log_every = int(train_cfg.get("log_every", 20))
    eval_every = int(train_cfg.get("eval_every", 200))
    save_every = int(train_cfg.get("save_every", 500))

    # Build optimizer + eagerly allocate real AdamW states & L2-SP anchor immediately after model.to(device)
    # so steady-state VRAM is reserved upfront before dataset/dataloader init.
    param_groups = build_route_b_param_groups(
        model,
        lr_lora=float(train_cfg.get("lr_lora", 3e-5)),
        lr_lm_head=float(train_cfg.get("lr_lm_head", 1e-4)),
        lr_embed=float(train_cfg.get("lr_embed", 3e-5)),
        lr_action_expert=float(train_cfg.get("lr_action_expert", 3e-5)),
        lr_think_elapsed=float(train_cfg.get("lr_think_elapsed", 1e-4)),
        lr_expert_lora=(
            float(train_cfg["lr_expert_lora"]) if train_cfg.get("lr_expert_lora") is not None else None
        ),
        lr_router=float(train_cfg.get("lr_router", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    preinit_adamw_state(optimizer)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=max_steps)

    # Optional L2 weight anchor toward pretrained Base VLA Action Expert (prevents motor-manifold drift)
    expert_anchor_lambda = float(train_cfg.get("expert_anchor_lambda", 0.0))
    expert_anchor_pairs: List[tuple[torch.nn.Parameter, torch.Tensor]] = []
    if expert_anchor_lambda > 0.0:
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(
                k in name
                for k in (
                    "expert_layers",
                    "expert_final_norm",
                    "prefix_proj",
                    "action_in_proj",
                    "action_out_proj",
                    "time_mlp",
                    "action_pos_embed",
                )
            ):
                expert_anchor_pairs.append((p, p.detach().clone()))
        print(
            f"[{variant_name}] Enabled Action Expert L2 anchor: lambda={expert_anchor_lambda} "
            f"across {len(expert_anchor_pairs)} tensors",
            flush=True,
        )

    shared_ep_cache = _LRUEpisodeCache(max_items=256)
    preload_eps = bool(data_cfg.get("preload", False))
    dedup_thresh = float(data_cfg.get("dedup_rescue_motion_thresh", 0.0))
    dedup_grip = float(data_cfg.get("dedup_rescue_grip_thresh", 0.08))
    ds_common_kwargs = dict(
        manifest_path=manifest_path,
        mode=mode,
        action_horizon=int(data_cfg.get("action_horizon", 32)),
        trigger_window=int(data_cfg.get("trigger_window", 16)),
        persist_extra_chunks=int(data_cfg.get("persist_extra_chunks", 3)),
        use_descriptive_think=bool(data_cfg.get("use_descriptive_think", False)),
        preload=preload_eps,
        shared_cache=shared_ep_cache,
        dedup_rescue_motion_thresh=dedup_thresh,
        dedup_rescue_grip_thresh=dedup_grip,
        prev_qpos_stride=int(data_cfg.get("prev_qpos_stride", 16)),
        trim_rescue_tail=bool(data_cfg.get("trim_rescue_tail", mode == "dual_mode")),
    )
    if data_cfg.get("cot_prompt"):
        ds_common_kwargs["cot_prompt"] = str(data_cfg["cot_prompt"])
    if data_cfg.get("control_frequency") is not None:
        ds_common_kwargs["control_frequency"] = data_cfg["control_frequency"]
    train_ds = CausalVLADataset(split="train", **ds_common_kwargs)
    val_ds = CausalVLADataset(split="val", **ds_common_kwargs)
    collator = CausalBatchCollator(
        processor=processor,
        mode=mode,
        think_trigger_weight=float(train_cfg.get("think_trigger_weight", 2.5)),
        action_start_weight=float(train_cfg.get("action_start_weight", 1.0)),
    )
    sampler = train_ds.build_weighted_sampler(
        trigger_ratio=float(data_cfg.get("sample_trigger_ratio", 0.18)),
        persist_ratio=float(data_cfg.get("sample_persist_ratio", 0.22)),
        rescue_action_ratio=float(data_cfg.get("sample_rescue_action_ratio", 0.50)),
        task_balanced=bool(data_cfg.get("task_balanced", False)),
    )

    batch_size = int(train_cfg.get("batch_size", 4))
    grad_accum = int(train_cfg.get("grad_accum", 4))
    num_workers = int(train_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collator,
        drop_last=True,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_eval_ds = _build_stratified_val_subset(val_ds, max_samples=int(train_cfg.get("val_max_samples", 256)), seed=seed) if len(val_ds) > 0 else None
    val_loader = (
        DataLoader(
            val_eval_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=max(1, num_workers // 2),
            collate_fn=collator,
            pin_memory=True,
            persistent_workers=False,
        )
        if val_eval_ds is not None and len(val_eval_ds) > 0
        else None
    )

    # Optional VQA retention co-training dataloader (lazy LRU cache avoids multi-minute startup stall!)
    # Runs ONCE per optimizer step (outside grad_accum loop) for exact unbiased E[vqa_loss_weight * L_VQA] at ~4x lower overhead.
    vqa_loss_weight = float(train_cfg.get("vqa_loss_weight", 0.0))
    vqa_iter = None
    if vqa_jsonl is not None and Path(vqa_jsonl).is_file() and vqa_loss_weight > 0.0 and mode != "pure_distillation":
        vqa_ds = LocalVQADataset(vqa_jsonl=vqa_jsonl, think_manifest_path=None, preload=preload_eps, shared_cache=shared_ep_cache)
        vqa_bs = int(train_cfg.get("vqa_batch_size", max(2, batch_size)))
        vqa_loader = DataLoader(
            vqa_ds,
            batch_size=vqa_bs,
            shuffle=True,
            num_workers=max(1, num_workers // 2),
            collate_fn=VQABatchCollator(processor),
            drop_last=True,
            pin_memory=True,
            persistent_workers=True,
        )
        vqa_iter = _cycle(vqa_loader)

    print(
        f"[{variant_name}] train_stats={train_ds.stats()} | val_frames={len(val_ds)} | "
        f"params={summarize_trainable_params(model)} | max_steps={max_steps} | preload={preload_eps}",
        flush=True,
    )
    (output_dir / "resolved_config.json").write_text(
        json.dumps({"variant": variant_name, "config": cfg, "train_stats": train_ds.stats()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_iter = _cycle(train_loader)
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for step in range(1, max_steps + 1):
        acc_metrics: Dict[str, float] = {
            "total_loss": 0.0,
            "action_loss": 0.0,
            "ntp_loss": 0.0,
            "router_loss": 0.0,
            "vqa_loss": 0.0,
            "anchor_rms": 0.0,
        }
        for _ in range(grad_accum):
            batch = _to_device(next(train_iter), device)
            with device_autocast(device, torch.bfloat16):
                out = model(batch)
                loss = out["total_loss"] / float(grad_accum)
            loss.backward()
            acc_metrics["total_loss"] += float(out["total_loss"].detach().item()) / float(grad_accum)
            acc_metrics["action_loss"] += float(out["action_loss"].detach().item()) / float(grad_accum)
            if "ntp_loss" in out and isinstance(out["ntp_loss"], torch.Tensor):
                acc_metrics["ntp_loss"] += float(out["ntp_loss"].detach().item()) / float(grad_accum)
            if "router_loss" in out and isinstance(out["router_loss"], torch.Tensor):
                acc_metrics["router_loss"] += float(out["router_loss"].detach().item()) / float(grad_accum)

        if vqa_iter is not None:
            vqa_batch = _to_device(next(vqa_iter), device)
            with device_autocast(device, torch.bfloat16):
                vqa_out = model.qwen_pi.qwen_vl_interface.model(**vqa_batch)
                v_loss = vqa_out.loss * vqa_loss_weight
            v_loss.backward()
            acc_metrics["vqa_loss"] = float(vqa_out.loss.detach().item())

        torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]], max_norm=grad_clip
        )
        optimizer.step()

        if expert_anchor_pairs:
            # Decoupled L2-SP anchor toward pretrained Base VLA Action Expert (scale-invariant, 0 backward VRAM)
            exp_lr = float(
                next(
                    (g["lr"] for g in optimizer.param_groups if g.get("name") == "action_expert"),
                    scheduler.get_last_lr()[0],
                )
            )
            alpha = min(0.5, exp_lr * expert_anchor_lambda)
            sq_sum = 0.0
            n_el = 0
            with torch.no_grad():
                for p, p0 in expert_anchor_pairs:
                    if alpha > 0.0:
                        p.add_(p0 - p, alpha=alpha)
                    diff = p.float() - p0.float()
                    sq_sum += float((diff * diff).sum().item())
                    n_el += int(p.numel())
            acc_metrics["anchor_rms"] = (sq_sum / float(max(n_el, 1))) ** 0.5

        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % log_every == 0 or step == max_steps:
            rec: Dict[str, Any] = {
                "step": step,
                **{k: round(v, 5) for k, v in acc_metrics.items()},
                "lr": scheduler.get_last_lr()[0],
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            if device.type == "cuda":
                rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
            if step % eval_every == 0 or step == max_steps:
                rec.update(evaluate_validation(model, val_loader, device=device, max_batches=max(64, len(val_loader) if val_loader else 64)))
            history.append(rec)
            print(f"  [{variant_name}] {rec}", flush=True)

        if step % save_every == 0 or step == max_steps:
            ck = ckpt_dir / f"step_{step:06d}.pt"
            save_trainable_checkpoint(
                model,
                ck,
                extra_meta={"variant": variant_name, "mode": mode, "step": step, "config": cfg},
            )
            print(f"  [{variant_name}] Saved checkpoint -> {ck}", flush=True)

    (output_dir / "train_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    final_ckpt = ckpt_dir / f"step_{max_steps:06d}.pt"
    print(f"[{variant_name} DONE] Final checkpoint -> {final_ckpt}", flush=True)
    return final_ckpt
