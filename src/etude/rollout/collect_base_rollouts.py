"""Full-frame Base VLA + ProgressHead rollout collector for RoboTwin 2.0.

Records EVERY physical `take_action` step into `full_video.mp4` and stores a lightweight
deterministic replay archive (`replay_trace.pt`, `meta.json`, `diag_curve.png`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ETUDE_ROOT = Path(__file__).resolve().parents[3]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))

from etude.progress import ProgressHead, ProgressStallMonitor, StallTriggerResult
from etude.serving.vla_client import VLAServerClient
from etude.sim import (
    RoboTwinContext,
    build_task_args,
    capture_head_rgb,
    create_task_env,
    generate_instruction,
    snapshot_env_state,
)
from etude.sim.scene_objects import discover_scene_objects
from etude.vla import VLActQwenPIPolicy


def _serialize_trigger(trig: StallTriggerResult) -> Dict[str, Any]:
    return {
        "triggered": bool(trig.triggered),
        "reason": str(trig.reason),
        "t_now": int(trig.t_now),
        "t_stall": int(trig.t_stall),
        "t_pre_stall": int(trig.t_pre_stall),
        "stall_hist_idx": int(trig.stall_hist_idx),
        "peak_progress": float(trig.peak_progress),
        "current_progress": float(trig.current_progress),
        "keyframe_steps": [int(s) for s in trig.keyframe_steps],
        "keyframe_labels": list(trig.keyframe_labels),
        "anchor_steps": [int(s) for s in trig.anchor_steps],
    }


def save_diag_curve(
    save_path: Path,
    task_name: str,
    task_config: str,
    ep_idx: int,
    seed: int,
    instruction: str,
    success: bool,
    total_steps: int,
    chunk_steps: List[int],
    chunk_prog: List[float],
    chunk_delta: List[float],
    first_trigger: Optional[StallTriggerResult],
    full_frames: List[np.ndarray],
) -> None:
    """Save diagnostic figure combining ProgressHead curve with full-frame filmstrip."""
    fig = plt.figure(figsize=(15, 7.5), dpi=130)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.35, 1.0], hspace=0.35, wspace=0.08)

    ax = fig.add_subplot(gs[0, :])
    ax.plot(chunk_steps, chunk_prog, "-o", color="#1f77b4", lw=2.0, ms=4.5, label="Progress p_t")
    ax.plot(chunk_steps, chunk_delta, "--s", color="#ff7f0e", lw=1.4, ms=3.5, alpha=0.85, label="Window Delta p")
    ax.axhline(0.0, color="#888888", lw=0.8, ls=":")

    trig_note = "No Stall Trigger"
    if first_trigger is not None and first_trigger.triggered:
        t_s, t_n = first_trigger.t_stall, first_trigger.t_now
        ax.axvspan(t_s, t_n, color="#e74c3c", alpha=0.14, label=f"Stall Interval [{t_s}, {t_n}]")
        ax.axvline(t_s, color="#d62728", ls="--", lw=1.6, label=f"t_stall={t_s}")
        ax.axvline(t_n, color="#8e44ad", ls="-.", lw=1.6, label=f"t_now={t_n}")
        trig_note = f"ALARM: t_stall={t_s}, t_now={t_n} | {first_trigger.reason}"

    status = "SUCCESS" if success else "FAIL"
    color_title = "#1e8449" if success else "#c0392b"
    ax.set_title(
        f"[{status}] {task_name} ({task_config}) | ep={ep_idx:02d} seed={seed} | "
        f"steps={total_steps} | full_frames={len(full_frames)}\n"
        f"Instr: {instruction}\n{trig_note}",
        fontsize=10.5,
        color=color_title,
        pad=8,
    )
    ax.set_xlabel("Simulation Control Step (take_action_cnt)")
    ax.set_ylabel("Progress / Delta")
    ax.set_ylim(-0.55, 1.12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)

    # Bottom row: 6 full-video frames (highlighting t_stall & t_now when triggered)
    n_f = len(full_frames)
    if n_f > 0:
        if first_trigger is not None and first_trigger.triggered:
            t_s = min(first_trigger.t_stall, n_f - 1)
            t_n = min(first_trigger.t_now, n_f - 1)
            mid1 = int(round(t_s + 0.33 * (t_n - t_s)))
            mid2 = int(round(t_s + 0.67 * (t_n - t_s)))
            pick_steps = [0, t_s, mid1, mid2, t_n, n_f - 1]
            pick_tags = ["Start", "t_stall", "Mid-1", "Mid-2", "t_now", "End"]
        else:
            pick_steps = np.linspace(0, n_f - 1, 6).round().astype(int).tolist()
            pick_tags = [f"Frame {i+1}/6" for i in range(6)]

        for col, (st, tag) in enumerate(zip(pick_steps, pick_tags)):
            ax_img = fig.add_subplot(gs[1, col])
            ax_img.imshow(full_frames[st])
            ax_img.set_title(f"{tag}\nstep={st}", fontsize=8.5)
            ax_img.axis("off")

    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect full-frame Base VLA + ProgressHead rollouts on RoboTwin 2.0")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument("--task", type=str, default="hanging_mug")
    parser.add_argument("--task-config", type=str, default="demo_clean")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=100000)
    parser.add_argument("--cohort-summary", type=Path, help="Repeat the ordered seeds and exact instructions from an earlier rollout summary")
    parser.add_argument("--exec-steps", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--vla-server-url", help="Use a resident VLAct and ProgressHead server for inference")
    parser.add_argument("--output-dir", type=str, required=True)
    # Monitor hyperparams (aligned with ProgressHead robotwin_clean10 config)
    parser.add_argument("--window-chunks", type=int, default=4)
    parser.add_argument("--min-progress-gain", type=float, default=0.03)
    parser.add_argument("--regression-drop", type=float, default=0.15)
    parser.add_argument("--confirm-chunks", type=int, default=2)
    parser.add_argument("--plateau-tol", type=float, default=0.035)
    args = parser.parse_args()

    cohort = None
    if args.cohort_summary:
        stored = json.loads(args.cohort_summary.read_text(encoding="utf-8"))
        if stored["task_name"] != args.task or stored["task_config"] != args.task_config:
            parser.error("The cohort must use the requested task and task configuration")
        cohort = {int(row["seed"]): row["instruction"] for row in stored["episodes"]}
        if not cohort or len(cohort) != len(stored["episodes"]):
            parser.error("The cohort must contain unique seeds and one instruction per seed")
        requested_episodes = len(cohort)
        seed_candidates = cohort.keys()
    else:
        requested_episodes = args.num_episodes
        seed_candidates = range(args.base_seed, args.base_seed + requested_episodes * 15)

    root = Path(args.etude_root).resolve()
    sim_root = root / "simulators" / "RoboTwin" / "simulator"
    vlact_root = root / "third_party" / "VLAct"
    vla_ckpt_dir = root / "checkpoints" / "vla" / "starvla" / "VLAct_Qwen3PI_Robotwin_Finetune"
    base_vlm_dir = root / "checkpoints" / "vlm" / "Qwen3-VL-4B-Instruct"
    expert_cfg_json = root / "configs" / "qwen3_0.6b_config.json"
    progress_ckpt_path = root / "checkpoints" / "progress_head" / "robotwin_clean10" / "progress_head_best.pt"

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    server = VLAServerClient(args.vla_server_url) if args.vla_server_url else None
    if server:
        health = server.health()
        if not health.get("ready"):
            raise RuntimeError(f"VLA server at {args.vla_server_url} is not ready")
        print(f"[Collect] Using {health.get('model_name')} at {args.vla_server_url}", flush=True)
    else:
        print(f"[Collect] Loading VLAct QwenPI_v4 on {device}...", flush=True)
        policy = VLActQwenPIPolicy(
            ckpt_dir=vla_ckpt_dir,
            base_vlm_dir=base_vlm_dir,
            expert_config_json=expert_cfg_json,
            vlact_root=vlact_root,
            device=str(device),
        )
        prog_ckpt = torch.load(progress_ckpt_path, map_location="cpu", weights_only=False)
        head = ProgressHead(
            input_dim=int(prog_ckpt["input_dim"]),
            hidden_dim=int(prog_ckpt["hidden_dim"]),
            dropout=0.0,
        ).to(device)
        head.load_state_dict(prog_ckpt["state_dict"])
        head.eval()

    task_args = build_task_args(sim_root, args.task, args.task_config, enable_depth=False)
    task_env = create_task_env(sim_root, args.task)

    with RoboTwinContext(sim_root):
        from envs.utils.create_actor import UnStableError

    collected = 0
    episode_metas: List[Dict[str, Any]] = []

    for now_seed in seed_candidates:
        if collected >= requested_episodes:
            break
        # 1. Official expert solvability check (matches eval_policy.py)
        with RoboTwinContext(sim_root):
            t_chk = time.perf_counter()
            try:
                task_env.setup_demo(now_ep_num=collected, seed=now_seed, is_test=True, **task_args)
                ep_info = task_env.play_once()
                solvable = bool(task_env.plan_success and task_env.check_success())
                task_env.close_env()
            except UnStableError as exc:
                task_env.close_env()
                if cohort is not None:
                    raise RuntimeError(f"Recorded cohort seed {now_seed} became unstable") from exc
                print(f"  [SeedCheck] seed={now_seed} UnStableError -> skip", flush=True)
                continue
            except Exception as exc:
                task_env.close_env()
                if cohort is not None:
                    raise RuntimeError(f"Expert check failed for cohort seed {now_seed}") from exc
                print(f"  [SeedCheck] seed={now_seed} error={exc} -> skip", flush=True)
                continue

        if not solvable:
            if cohort is not None:
                raise RuntimeError(f"Recorded cohort seed {now_seed} did not pass the expert check")
            print(f"  [SeedCheck] seed={now_seed} unsolvable ({time.perf_counter()-t_chk:.1f}s) -> skip", flush=True)
            continue

        instruction = cohort[now_seed] if cohort is not None else generate_instruction(
            sim_root, args.task, ep_info, now_seed, instruction_type="seen"
        )
        print(
            f"\n[Episode {collected+1:02d}/{requested_episodes}] seed={now_seed} "
            f"(seed_check={time.perf_counter()-t_chk:.1f}s) | instr='{instruction}'",
            flush=True,
        )

        # 2. Reset clean test episode & execute full-frame rollout
        monitor = ProgressStallMonitor(
            window_chunks=args.window_chunks,
            min_progress_gain=args.min_progress_gain,
            regression_drop=args.regression_drop,
            min_chunks_before_trigger=3,
            cooldown_chunks=3,
            confirm_chunks=args.confirm_chunks,
            plateau_tol=args.plateau_tol,
            pre_stall_offset_steps=64,
            all_views_per_anchor=True,
        )

        executed_actions: List[np.ndarray] = []
        full_video_frames: List[np.ndarray] = []
        chunk_steps: List[int] = []
        chunk_prog: List[float] = []
        chunk_delta: List[float] = []
        chunk_snapshots: List[Dict[str, Any]] = []
        all_triggers: List[StallTriggerResult] = []
        first_trigger: Optional[StallTriggerResult] = None

        t_ep0 = time.perf_counter()
        vla_time_total = 0.0
        sim_step_time_total = 0.0
        frame_cap_time_total = 0.0

        with RoboTwinContext(sim_root):
            task_env.setup_demo(now_ep_num=collected, seed=now_seed, is_test=True, **task_args)
            task_env.set_instruction(instruction=instruction)
            scene_objects = discover_scene_objects(task_env)
            step_lim = int(args.max_steps) if args.max_steps is not None else int(task_env.step_lim)

            chunk_idx = 0
            while task_env.take_action_cnt < step_lim:
                obs = task_env.get_obs()
                head_rgb = np.asarray(obs["observation"]["head_camera"]["rgb"], dtype=np.uint8).copy()
                left_rgb = np.asarray(obs["observation"]["left_camera"]["rgb"], dtype=np.uint8).copy()
                right_rgb = np.asarray(obs["observation"]["right_camera"]["rgb"], dtype=np.uint8).copy()
                joint_vec = np.asarray(obs["joint_action"]["vector"], dtype=np.float32).copy()

                cur_step = int(task_env.take_action_cnt)
                if cur_step == 0 and len(full_video_frames) == 0:
                    full_video_frames.append(head_rgb.copy())

                snap = snapshot_env_state(task_env, scene_objects)
                snap["head_rgb"] = head_rgb.copy()
                chunk_snapshots.append(snap)

                t_vla0 = time.perf_counter()
                images = [head_rgb, left_rgb, right_rgb]
                h_prev = monitor.window_start_pooled_emb
                if server:
                    prediction = server.predict(
                        images, instruction, seed=42 + chunk_idx,
                        h_prev=h_prev.numpy() if h_prev is not None else None, return_emb=True,
                    )
                    action_chunk = prediction["actions"]
                    h_curr = torch.from_numpy(prediction["pooled_emb"]).reshape(1, -1)
                    p_val = prediction["progress"]
                    dp_val = prediction["delta_progress"] or 0.0
                else:
                    action_chunk, h_curr = policy.predict_chunk_and_feature(images, instruction, seed=42 + chunk_idx)
                    with torch.no_grad():
                        p_out = head(h_curr.to(device), h_prev=h_prev.to(device) if h_prev is not None else None)
                        p_val = float(p_out["progress"][0].item())
                        dp_val = float(p_out["delta_progress"][0].item()) if "delta_progress" in p_out else 0.0
                vla_time_total += time.perf_counter() - t_vla0

                chunk_steps.append(cur_step)
                chunk_prog.append(p_val)
                chunk_delta.append(dp_val)

                trig = monitor.update(
                    step=cur_step,
                    chunk_idx=chunk_idx,
                    agentview=head_rgb,
                    wrist=left_rgb,
                    right_wrist=right_rgb,
                    joint_state=joint_vec,
                    progress=p_val,
                    delta_progress=dp_val,
                    pooled_emb=h_curr.cpu(),
                )
                if trig.triggered:
                    all_triggers.append(trig)
                    if first_trigger is None:
                        first_trigger = trig

                chunk_idx += 1
                exec_n = min(int(args.exec_steps), int(action_chunk.shape[0]))
                for sub_i in range(exec_n):
                    a = action_chunk[sub_i].astype(np.float32)
                    t_s0 = time.perf_counter()
                    task_env.take_action(a, action_type="qpos")
                    sim_step_time_total += time.perf_counter() - t_s0
                    executed_actions.append(a.copy())

                    t_c0 = time.perf_counter()
                    step_rgb = capture_head_rgb(task_env)
                    frame_cap_time_total += time.perf_counter() - t_c0
                    full_video_frames.append(step_rgb)
                    monitor.record_head_frame(int(task_env.take_action_cnt), step_rgb)

                    if task_env.eval_success or task_env.take_action_cnt >= step_lim:
                        break
                if task_env.eval_success:
                    break

            success = bool(task_env.eval_success or task_env.check_success())
            total_steps = int(task_env.take_action_cnt)
            final_snap = snapshot_env_state(task_env, scene_objects)
            final_snap["head_rgb"] = full_video_frames[-1].copy()
            chunk_snapshots.append(final_snap)
            task_env.close_env(clear_cache=True)

        ep_elapsed = time.perf_counter() - t_ep0
        tag = "SUCCESS" if success else "FAIL"
        ep_dir = out_dir / f"{args.task}_ep{collected:02d}_seed{now_seed}_{tag}"
        ep_dir.mkdir(parents=True, exist_ok=True)

        # Save full per-step video
        video_path = ep_dir / "full_video.mp4"
        imageio.mimsave(
            str(video_path),
            full_video_frames,
            fps=int(args.video_fps),
            codec="libx264",
            macro_block_size=1,
        )

        # Save lightweight deterministic replay archive
        triggers_ser = [_serialize_trigger(t) for t in all_triggers]
        first_trig_ser = _serialize_trigger(first_trigger) if first_trigger is not None else None
        actions_arr = (
            np.stack(executed_actions, axis=0).astype(np.float32)
            if executed_actions
            else np.zeros((0, 14), dtype=np.float32)
        )

        trace_path = ep_dir / "replay_trace.pt"
        torch.save(
            {
                "task_name": args.task,
                "task_config": args.task_config,
                "episode_idx": collected,
                "seed": int(now_seed),
                "instruction": instruction,
                "success": success,
                "total_steps": total_steps,
                "exec_steps": int(args.exec_steps),
                "video_fps": int(args.video_fps),
                "num_video_frames": len(full_video_frames),
                "executed_actions": actions_arr,
                "chunk_steps": chunk_steps,
                "chunk_progress": np.asarray(chunk_prog, dtype=np.float32),
                "chunk_delta_progress": np.asarray(chunk_delta, dtype=np.float32),
                "first_trigger": first_trig_ser,
                "all_triggers": triggers_ser,
                "chunk_snapshots": chunk_snapshots,
            },
            trace_path,
        )

        # Save diagnostic plot
        diag_path = ep_dir / "diag_curve.png"
        save_diag_curve(
            save_path=diag_path,
            task_name=args.task,
            task_config=args.task_config,
            ep_idx=collected,
            seed=now_seed,
            instruction=instruction,
            success=success,
            total_steps=total_steps,
            chunk_steps=chunk_steps,
            chunk_prog=chunk_prog,
            chunk_delta=chunk_delta,
            first_trigger=first_trigger,
            full_frames=full_video_frames,
        )

        # Save human-readable metadata JSON
        meta = {
            "task_name": args.task,
            "task_config": args.task_config,
            "episode_idx": collected,
            "seed": int(now_seed),
            "instruction": instruction,
            "success": success,
            "total_steps": total_steps,
            "exec_steps": int(args.exec_steps),
            "num_chunks": len(chunk_steps),
            "num_video_frames": len(full_video_frames),
            "video_fps": int(args.video_fps),
            "video_duration_sec": round(len(full_video_frames) / float(args.video_fps), 2),
            "p_start": round(chunk_prog[0], 4) if chunk_prog else None,
            "p_max": round(max(chunk_prog), 4) if chunk_prog else None,
            "p_end": round(chunk_prog[-1], 4) if chunk_prog else None,
            "triggered": bool(first_trigger is not None and first_trigger.triggered),
            "num_triggers": len(triggers_ser),
            "t_stall": None if first_trig_ser is None else first_trig_ser["t_stall"],
            "t_now": None if first_trig_ser is None else first_trig_ser["t_now"],
            "trigger_reason": "" if first_trig_ser is None else first_trig_ser["reason"],
            "all_trigger_pairs": [(t["t_stall"], t["t_now"]) for t in triggers_ser],
            "timing": {
                "episode_total_sec": round(ep_elapsed, 2),
                "vla_and_progress_sec": round(vla_time_total, 2),
                "sim_take_action_sec": round(sim_step_time_total, 2),
                "head_frame_capture_sec": round(frame_cap_time_total, 2),
            },
            "paths": {
                "episode_dir": str(ep_dir),
                "full_video": str(video_path),
                "replay_trace": str(trace_path),
                "diag_curve": str(diag_path),
            },
        }
        (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        episode_metas.append(meta)

        print(
            f"  -> [{tag:7s}] steps={total_steps:3d} frames={len(full_video_frames):3d} "
            f"time={ep_elapsed:.1f}s (vla={vla_time_total:.1f}s, sim={sim_step_time_total:.1f}s, cap={frame_cap_time_total:.1f}s) | "
            f"p={meta['p_start']:.2f}->{meta['p_end']:.2f} (max={meta['p_max']:.2f}) | "
            f"alarm={meta['triggered']} (t_stall={meta['t_stall']}, t_now={meta['t_now']})",
            flush=True,
        )

        collected += 1

    # Aggregate summary
    n_tot = len(episode_metas)
    n_suc = sum(1 for m in episode_metas if m["success"])
    n_fail = n_tot - n_suc
    n_trig_all = sum(1 for m in episode_metas if m["triggered"])
    n_trig_fail = sum(1 for m in episode_metas if (not m["success"]) and m["triggered"])
    n_trig_suc = sum(1 for m in episode_metas if m["success"] and m["triggered"])

    summary = {
        "task_name": args.task,
        "task_config": args.task_config,
        "exec_steps": int(args.exec_steps),
        "video_fps": int(args.video_fps),
        "num_episodes": n_tot,
        "cohort_summary": str(args.cohort_summary.resolve()) if args.cohort_summary else None,
        "num_success": n_suc,
        "num_fail": n_fail,
        "success_rate": round(n_suc / max(n_tot, 1), 4),
        "alarm_total": n_trig_all,
        "alarm_on_fail": n_trig_fail,
        "fail_recall": round(n_trig_fail / max(n_fail, 1), 4) if n_fail > 0 else None,
        "alarm_on_success": n_trig_suc,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "episodes": episode_metas,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[Collect] Completed {n_tot} episodes ({n_suc} SUCCESS, {n_fail} FAIL). Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
