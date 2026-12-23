"""Comprehensive offline validation & real generation diagnostics for trained `just_causal` checkpoints.

Computes:
  - Overall & per-task (`hanging_mug` vs `stack_blocks_three`, rescue vs base) `val_action_loss`,
    `val_ntp_loss`, `val_think_recall`, `val_normal_fpr`.
  - Real greedy KV-cached `decode_kv_cached_suffix` generation probes on 5 val trigger frames +
    5 val normal frames across all validation tasks.
  - For `persistent_think`: inspects `ThinkElapsedEncoder` learned signal norms across `Δt ∈ [0, 1]`
    and verifies zero-gating when `is_thinking == 0`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from .backbone import (
    DEFAULT_BASE_VLM_DIR,
    DEFAULT_CKPT_DIR,
    DEFAULT_EXPERT_CONFIG,
    DEFAULT_VLACT_ROOT,
    apply_route_b_lora,
    configure_vlm_gradient_checkpointing,
    device_autocast,
    load_base_qwen_pi_v4,
    load_trainable_checkpoint,
    resolve_inference_config,
)
from .dataset import CausalBatchCollator, CausalVLADataset
from .tokens import ACTION_START_TOKEN_ID, THINK_START_TOKEN_ID


def _load_variant_model(
    *,
    mode: str,
    trained_ckpt: Path,
    cfg: Dict[str, Any],
    ckpt_dir: Path,
    base_vlm_dir: Path,
    expert_config: Path,
    vlact_root: Path,
    device: torch.device,
    attn_implementation: Optional[str] = None,
) -> tuple[torch.nn.Module, Any]:
    m_cfg = cfg.get("model", {})
    qpi, _ = load_base_qwen_pi_v4(
        ckpt_dir=ckpt_dir,
        base_vlm_dir=base_vlm_dir,
        expert_config_json=expert_config,
        vlact_root=vlact_root,
        enable_gradient_checkpointing=False,
        attn_implementation=attn_implementation,
    )
    use_lm = mode != "pure_distillation"
    if mode == "dual_mode":
        from etude.vla_train.just_causal.dual_mode.expert_lora import (
            apply_dual_mode_vlm_lora,
            attach_rescue_expert_lora,
        )
        from etude.vla_train.just_causal.dual_mode.model import DualModeCausalVLA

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
    else:
        apply_route_b_lora(
            qpi,
            lora_r=int(m_cfg.get("lora_r", 32)),
            lora_alpha=int(m_cfg.get("lora_alpha", 64)),
            lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
            unfreeze_lm_head=use_lm,
            train_routing_embed_rows=use_lm,
            freeze_vision_encoder=True,
            freeze_action_expert=False,
            enable_gradient_checkpointing=False,
        )
        if mode == "pure_distillation":
            from etude.vla_train.just_causal.pure_distillation.model import PureDistillationVLA

            model = PureDistillationVLA(qpi)
        elif mode == "single_step_think":
            from etude.vla_train.just_causal.single_step_think.model import SingleStepCausalVLA

            model = SingleStepCausalVLA(qpi, ntp_loss_weight=float(m_cfg.get("ntp_loss_weight", 0.5)))
        elif mode == "persistent_think":
            from etude.vla_train.just_causal.persistent_think.model import PersistentCausalVLA

            model = PersistentCausalVLA(
                qpi,
                ntp_loss_weight=float(m_cfg.get("ntp_loss_weight", 0.5)),
                elapsed_max_norm=float(m_cfg.get("elapsed_max_norm", 0.0)),
                freeze_think_elapsed=bool(m_cfg.get("freeze_think_elapsed", False)),
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    load_trainable_checkpoint(model, trained_ckpt, strict_keys=False)
    configure_vlm_gradient_checkpointing(qpi, enabled=False)
    target_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=target_dtype).eval()
    return model, qpi.qwen_vl_interface.processor


def _stratified_indices(val_ds: CausalVLADataset, max_per_bucket: int = 80, seed: int = 42) -> List[int]:
    rng = random.Random(int(seed))
    buckets: Dict[tuple, List[int]] = {}
    for idx, row in enumerate(val_ds.index):
        ep = val_ds.episodes[row["ep_idx"]]
        key = (str(ep["task_name"]), bool(row["is_rescue"]), str(row["sample_type"]))
        buckets.setdefault(key, []).append(idx)
    chosen: List[int] = []
    for key in sorted(buckets.keys()):
        idxs = list(buckets[key])
        rng.shuffle(idxs)
        chosen.extend(idxs[: int(max_per_bucket)])
    chosen.sort()
    return chosen


@torch.inference_mode()
def run_diagnostics(
    *,
    mode: str,
    trained_ckpt: Path,
    manifest_path: Path,
    config_path: Optional[Path],
    output_json: Path,
    device_str: str = "cuda:0",
    max_per_bucket: int = 80,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    default_cfg = Path(__file__).resolve().parents[1] / mode / "config.yaml"
    cfg, _ckpt_meta = resolve_inference_config(trained_ckpt, config_path, default_cfg)
    device = torch.device(device_str)
    model, processor = _load_variant_model(
        mode=mode,
        trained_ckpt=trained_ckpt,
        cfg=cfg,
        ckpt_dir=DEFAULT_CKPT_DIR,
        base_vlm_dir=DEFAULT_BASE_VLM_DIR,
        expert_config=DEFAULT_EXPERT_CONFIG,
        vlact_root=DEFAULT_VLACT_ROOT,
        device=device,
    )

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    val_ds = CausalVLADataset(
        manifest_path=manifest_path,
        split="val",
        mode=mode,
        action_horizon=int(data_cfg.get("action_horizon", 32)),
        trigger_window=int(data_cfg.get("trigger_window", 16)),
        persist_extra_chunks=int(data_cfg.get("persist_extra_chunks", 3)),
        use_descriptive_think=bool(data_cfg.get("use_descriptive_think", False)),
        dedup_rescue_motion_thresh=float(data_cfg.get("dedup_rescue_motion_thresh", 0.0)),
        dedup_rescue_grip_thresh=float(data_cfg.get("dedup_rescue_grip_thresh", 0.08)),
    )
    collator = CausalBatchCollator(
        processor=processor,
        mode=mode,
        think_trigger_weight=float(train_cfg.get("think_trigger_weight", 2.5)),
        action_start_weight=float(train_cfg.get("action_start_weight", 1.0)),
    )

    # 1. Stratified per-task + per-source evaluation (batch_size=1 for exact per-slice breakdown, fast!)
    eval_idxs = _stratified_indices(val_ds, max_per_bucket=max_per_bucket, seed=seed)
    # Group indices by (task_name, is_rescue, sample_type) and batch within each homogeneous slice!
    slice_map: Dict[tuple, List[int]] = {}
    for idx in eval_idxs:
        row = val_ds.index[idx]
        ep = val_ds.episodes[row["ep_idx"]]
        slice_map.setdefault((str(ep["task_name"]), bool(row["is_rescue"]), str(row["sample_type"])), []).append(idx)

    overall_action_sum = 0.0
    overall_action_n = 0
    overall_ntp_sum = 0.0
    overall_ntp_n = 0
    overall_counts = {"trigger_total": 0, "trigger_correct": 0, "normal_total": 0, "normal_false_think": 0}
    by_task: Dict[str, Dict[str, Any]] = {}
    by_slice: Dict[str, Dict[str, Any]] = {}

    for (task_name, is_rescue, s_type), idxs in sorted(slice_map.items()):
        loader = DataLoader(Subset(val_ds, idxs), batch_size=4, shuffle=False, num_workers=2, collate_fn=collator)
        s_act_sum, s_ntp_sum, s_n = 0.0, 0.0, 0
        s_ntp_n = 0
        s_counts = {"trigger_total": 0, "trigger_correct": 0, "normal_total": 0, "normal_false_think": 0}
        for batch in loader:
            bsz = int(batch["actions"].shape[0])
            b_dev = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            with device_autocast(device, torch.bfloat16):
                out = model(b_dev)
            act_v = float(out["action_loss"].item())
            s_act_sum += act_v * bsz
            s_n += bsz
            if "ntp_loss" in out and isinstance(out["ntp_loss"], torch.Tensor) and s_type != "think_persist":
                ntp_v = float(out["ntp_loss"].item())
                s_ntp_sum += ntp_v * bsz
                s_ntp_n += bsz
            for ck, cv in (out.get("routing_counts") or {}).items():
                if ck in s_counts:
                    s_counts[ck] += int(cv)
                    overall_counts[ck] += int(cv)

        overall_action_sum += s_act_sum
        overall_action_n += s_n
        overall_ntp_sum += s_ntp_sum
        overall_ntp_n += s_ntp_n

        slice_key = f"{task_name}|{'rescue' if is_rescue else 'base'}|{s_type}"
        by_slice[slice_key] = {
            "n": s_n,
            "action_loss": round(s_act_sum / max(s_n, 1), 5),
            "ntp_loss": round(s_ntp_sum / max(s_ntp_n, 1), 5) if s_ntp_n > 0 else None,
            **{k: v for k, v in s_counts.items() if v > 0},
        }

        t_rec = by_task.setdefault(
            task_name,
            {
                "action_sum": 0.0,
                "action_n": 0,
                "rescue_action_sum": 0.0,
                "rescue_action_n": 0,
                "base_action_sum": 0.0,
                "base_action_n": 0,
                "ntp_sum": 0.0,
                "ntp_n": 0,
                "trigger_total": 0,
                "trigger_correct": 0,
                "normal_total": 0,
                "normal_false_think": 0,
            },
        )
        t_rec["action_sum"] += s_act_sum
        t_rec["action_n"] += s_n
        if is_rescue:
            t_rec["rescue_action_sum"] += s_act_sum
            t_rec["rescue_action_n"] += s_n
        else:
            t_rec["base_action_sum"] += s_act_sum
            t_rec["base_action_n"] += s_n
        t_rec["ntp_sum"] += s_ntp_sum
        t_rec["ntp_n"] += s_ntp_n
        for ck in s_counts:
            t_rec[ck] += s_counts[ck]

    task_summary: Dict[str, Dict[str, Any]] = {}
    for task_name, tr in sorted(by_task.items()):
        ts: Dict[str, Any] = {
            "val_action_loss": round(tr["action_sum"] / max(tr["action_n"], 1), 5),
            "val_rescue_action_loss": round(tr["rescue_action_sum"] / max(tr["rescue_action_n"], 1), 5) if tr["rescue_action_n"] else None,
            "val_base_action_loss": round(tr["base_action_sum"] / max(tr["base_action_n"], 1), 5) if tr["base_action_n"] else None,
            "val_ntp_loss": round(tr["ntp_sum"] / max(tr["ntp_n"], 1), 5) if tr["ntp_n"] else None,
            "n_frames": tr["action_n"],
        }
        if tr["trigger_total"] > 0:
            ts["val_think_recall"] = round(tr["trigger_correct"] / tr["trigger_total"], 4)
            ts["trigger_n"] = tr["trigger_total"]
        if tr["normal_total"] > 0:
            ts["val_normal_fpr"] = round(tr["normal_false_think"] / tr["normal_total"], 4)
            ts["normal_n"] = tr["normal_total"]
        task_summary[task_name] = ts

    # 2. Real greedy KV-cached generation probes on 5 val trigger frames + 5 val normal frames
    gen_probes: Dict[str, List[Dict[str, Any]]] = {"trigger_probes": [], "normal_probes": []}
    if mode != "pure_distillation":
        from etude.vla_train.just_causal.single_step_think.policy import decode_kv_cached_suffix

        vlm = model.qwen_pi.qwen_vl_interface.model
        # Pick 5 diverse trigger frames (frame_idx=0 across val rescue episodes, mixing both tasks)
        trig_cands: List[int] = []
        norm_cands: List[int] = []
        seen_trig_eps = set()
        seen_norm_eps = set()
        for idx, row in enumerate(val_ds.index):
            ep = val_ds.episodes[row["ep_idx"]]
            eid = ep["episode_id"]
            if row["sample_type"] == "think_trigger" and row["frame_idx"] == 0 and eid not in seen_trig_eps:
                seen_trig_eps.add(eid)
                trig_cands.append(idx)
            elif (not row["is_rescue"]) and row["frame_idx"] == min(64, int(ep["num_frames"]) // 2) and eid not in seen_norm_eps:
                seen_norm_eps.add(eid)
                norm_cands.append(idx)

        # Balance across tasks (e.g., 3 hanging_mug + 2 stack_blocks_three)
        def _pick_balanced(cands: List[int], k: int = 5) -> List[int]:
            by_t: Dict[str, List[int]] = {}
            for c in cands:
                tn = val_ds.episodes[val_ds.index[c]["ep_idx"]]["task_name"]
                by_t.setdefault(tn, []).append(c)
            picked: List[int] = []
            keys = sorted(by_t.keys())
            while len(picked) < k and any(by_t.values()):
                for tn in keys:
                    if by_t[tn] and len(picked) < k:
                        picked.append(by_t[tn].pop(0))
            return picked

        for probe_kind, cands in (("trigger_probes", _pick_balanced(trig_cands, 5)), ("normal_probes", _pick_balanced(norm_cands, 5))):
            for idx in cands:
                item = val_ds[idx]
                content = [{"type": "image", "image": im} for im in item["images"]]
                content.append({"type": "text", "text": item["prompt"]})
                enc = processor.apply_chat_template(
                    [[{"role": "user", "content": content}]],
                    tokenize=True,
                    padding=False,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(device)
                if mode == "dual_mode":
                    from etude.vla_train.just_causal.dual_mode.policy import _decode_rescue_think_only

                    _, h_mean, h_last = model.extract_base_vlm_features(
                        user_input_ids=enc["input_ids"],
                        user_attention_mask=enc["attention_mask"],
                        pixel_values=enc.get("pixel_values"),
                        image_grid_thw=enc.get("image_grid_thw"),
                    )
                    q_t = torch.as_tensor(item["qpos"], device=device, dtype=torch.float32).unsqueeze(0)
                    pq_t = torch.as_tensor(item["prev_qpos"], device=device, dtype=torch.float32).unsqueeze(0)
                    r_out = model.router(h_mean, h_last, qpos=q_t, prev_qpos=pq_t)
                    think_prob = float(r_out["trigger_prob"][0].item())
                    cal_thr = float(_ckpt_meta.get("calibrated_think_threshold", 0.5))
                    if think_prob >= cal_thr:
                        _, think_txt, _ = _decode_rescue_think_only(
                            vlm=vlm,
                            user_enc=enc,
                            tokenizer=processor.tokenizer,
                            max_think_tokens=80,
                        )
                        pred_mode = "think_trigger"
                    else:
                        pred_mode = "action"
                        think_txt = ""
                else:
                    _, pred_mode, think_txt, _, think_prob = decode_kv_cached_suffix(
                        vlm=vlm,
                        user_enc=enc,
                        tokenizer=processor.tokenizer,
                        think_threshold=None,
                        max_think_tokens=80,
                    )
                ep = val_ds.episodes[val_ds.index[idx]["ep_idx"]]
                gen_probes[probe_kind].append(
                    {
                        "episode_id": item["episode_id"],
                        "task_name": ep["task_name"],
                        "frame_idx": item["frame_idx"],
                        "gt_type": item["sample_type"],
                        "pred_mode": pred_mode,
                        "think_prob": round(think_prob, 4),
                        "pred_think": think_txt,
                        "gt_think": f"<think>{item['think_inner']}</think>" if item["think_inner"] else "",
                    }
                )

    # 3. For persistent_think: inspect ThinkElapsedEncoder learned magnitude across Δt ∈ [0, 1]
    elapsed_diag: Optional[Dict[str, Any]] = None
    if hasattr(model, "think_elapsed_encoder"):
        enc_mod = model.think_elapsed_encoder
        dts = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=device, dtype=torch.bfloat16)
        th_on = torch.ones_like(dts)
        th_off = torch.zeros_like(dts)
        out_on = enc_mod(dts, th_on).float()
        out_off = enc_mod(dts, th_off).float()
        # Compare against base flow-time embedding magnitude
        base_cond = model.qwen_pi._embed_timestep(torch.tensor([0.5], device=device, dtype=torch.bfloat16)).float()
        diffs = {}
        for i, dt_v in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
            diffs[f"dt_{dt_v:.2f}_l2"] = round(float(out_on[i].norm().item()), 5)
        pairwise_0_to_1 = round(float((out_on[-1] - out_on[0]).norm().item()), 5)
        elapsed_diag = {
            "norms_when_thinking": diffs,
            "delta_l2_dt0_to_dt1": pairwise_0_to_1,
            "max_abs_when_not_thinking": round(float(out_off.abs().max().item()), 8),
            "base_flow_time_cond_l2": round(float(base_cond.norm().item()), 5),
        }

    overall: Dict[str, Any] = {
        "mode": mode,
        "checkpoint": str(Path(trained_ckpt).resolve()),
        "val_action_loss": round(overall_action_sum / max(overall_action_n, 1), 5),
        "val_ntp_loss": round(overall_ntp_sum / max(overall_ntp_n, 1), 5) if overall_ntp_n > 0 else None,
        "val_think_recall": round(overall_counts["trigger_correct"] / overall_counts["trigger_total"], 4)
        if overall_counts["trigger_total"] > 0
        else None,
        "val_normal_fpr": round(overall_counts["normal_false_think"] / overall_counts["normal_total"], 4)
        if overall_counts["normal_total"] > 0
        else None,
        "routing_counts": overall_counts,
        "total_eval_frames": overall_action_n,
        "by_task": task_summary,
        "by_slice": by_slice,
        "generation_probes": gen_probes,
        "think_elapsed_encoder": elapsed_diag,
    }
    output_json = Path(output_json).resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Diag DONE] {mode} | val_action={overall['val_action_loss']} | val_ntp={overall['val_ntp_loss']} | "
        f"recall={overall['val_think_recall']} | fpr={overall['val_normal_fpr']} -> {output_json}",
        flush=True,
    )
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full validation & generation diagnostics on a trained checkpoint.")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["pure_distillation", "single_step_think", "persistent_think", "dual_mode"],
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-per-bucket", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_diagnostics(
        mode=args.mode,
        trained_ckpt=args.ckpt,
        manifest_path=args.manifest,
        config_path=args.config,
        output_json=args.output_json,
        device_str=args.device,
        max_per_bucket=args.max_per_bucket,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
