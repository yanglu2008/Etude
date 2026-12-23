"""Unified RoboTwin closed-loop evaluator across all `just_causal` variants + Base VLA.

Supports both `demo_clean` (Seen) and `demo_randomized` (OOD) under an identical rollout loop,
recording success rate, `<think>` trigger rate, persisted-chunk counts, step latency, per-episode
preview MP4 with live `<think>` banner, and optional counterfactual-override alignment tests.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import requests

from etude.sim.robotwin_env import (
    RoboTwinContext,
    build_task_args,
    capture_head_rgb,
    create_task_env,
    generate_instruction,
)

ETUDE_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_SIM_ROOT = ETUDE_ROOT / "simulators/RoboTwin/simulator"


class EvalPolicyProtocol(Protocol):
    def reset(self) -> None: ...

    def act(
        self,
        images_rgb: List[np.ndarray],
        instruction: str,
        *,
        exec_steps: int = 32,
        forced_think_override: Optional[str] = None,
        qpos: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Return dict with `actions_robotwin (32,14)`, `mode` ('action'|'think_trigger'|'think_persist'),
        `think_text`, `think_prob`, `elapsed_steps`, `latency_sec` (and optional `exec_steps`, `continue_prob`)."""
        ...


def _annotate_eval_frame(rgb: np.ndarray, step: int, mode: str, think_text: str) -> np.ndarray:
    img = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = img.shape[:2]
    color = (60, 200, 80) if mode == "action" else ((230, 60, 60) if mode == "think_trigger" else (240, 170, 40))
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, thickness=4)
    label = f"step={step} | {mode}"
    cv2.rectangle(img, (4, 4), (220, 26), (15, 15, 15), thickness=-1)
    cv2.putText(img, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if think_text:
        snippet = think_text[:64] + ("..." if len(think_text) > 64 else "")
        cv2.rectangle(img, (4, h - 24), (w - 4, h - 4), (15, 15, 15), thickness=-1)
        cv2.putText(img, snippet, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 240, 180), 1, cv2.LINE_AA)
    return img


def load_eval_policy(
    *,
    variant: str,
    trained_ckpt: Optional[Path],
    config_path: Optional[Path],
    device: str = "cuda:0",
    think_threshold: Optional[float] = None,
) -> EvalPolicyProtocol:
    if variant == "base_vla":
        from etude.vla.vlact_qwenpi import VLActQwenPIPolicy
        from .backbone import DEFAULT_BASE_VLM_DIR, DEFAULT_CKPT_DIR, DEFAULT_EXPERT_CONFIG, DEFAULT_VLACT_ROOT

        base = VLActQwenPIPolicy(
            ckpt_dir=DEFAULT_CKPT_DIR,
            base_vlm_dir=DEFAULT_BASE_VLM_DIR,
            expert_config_json=DEFAULT_EXPERT_CONFIG,
            vlact_root=DEFAULT_VLACT_ROOT,
            device=device,
        )

        class _BaseWrapper:
            def reset(self) -> None:
                pass

            def act(self, images_rgb, instruction, *, exec_steps=32, forced_think_override=None, qpos=None, **kwargs):
                del exec_steps, forced_think_override, qpos, kwargs
                t0 = time.perf_counter()
                acts, _ = base.predict_chunk_and_feature(images_rgb, instruction)
                return {
                    "actions_robotwin": acts,
                    "mode": "action",
                    "think_text": "",
                    "think_prob": 0.0,
                    "elapsed_steps": 0,
                    "latency_sec": round(time.perf_counter() - t0, 4),
                }

        return _BaseWrapper()

    if variant == "pure_distillation":
        from etude.vla_train.just_causal.pure_distillation.policy import PureDistillationPolicy

        assert trained_ckpt is not None
        return PureDistillationPolicy(trained_ckpt=trained_ckpt, config_path=config_path, device=device)

    if variant == "single_step_think":
        from etude.vla_train.just_causal.single_step_think.policy import SingleStepThinkPolicy

        assert trained_ckpt is not None
        return SingleStepThinkPolicy(
            trained_ckpt=trained_ckpt,
            config_path=config_path,
            device=device,
            think_threshold=think_threshold,
        )

    if variant == "persistent_think":
        from etude.vla_train.just_causal.persistent_think.policy import PersistentThinkPolicy

        assert trained_ckpt is not None
        return PersistentThinkPolicy(
            trained_ckpt=trained_ckpt,
            config_path=config_path,
            device=device,
            think_threshold=think_threshold,
        )

    if variant == "dual_mode":
        from etude.vla_train.just_causal.dual_mode.policy import DualModePolicy

        assert trained_ckpt is not None
        return DualModePolicy(
            trained_ckpt=trained_ckpt,
            config_path=config_path,
            device=device,
            think_threshold=think_threshold,
        )

    raise ValueError(f"Unknown eval variant: {variant}")


class RemoteEvalPolicyClient:
    """HTTP client talking to `eval_policy_server.py` with per-session persistence isolation."""

    def __init__(self, server_url: str, session_id: str, timeout: float = 180.0) -> None:
        self.server_url = str(server_url).rstrip("/")
        self.session_id = str(session_id)
        self.timeout = float(timeout)
        self._http = requests.Session()
        r = self._http.get(f"{self.server_url}/health", timeout=15.0)
        r.raise_for_status()
        info = r.json()
        if not info.get("ready"):
            raise RuntimeError(f"Eval policy server not ready: {info}")

    def reset(self) -> None:
        r = self._http.post(
            f"{self.server_url}/reset",
            json={"session_id": self.session_id},
            timeout=30.0,
        )
        r.raise_for_status()

    def act(
        self,
        images_rgb: List[np.ndarray],
        instruction: str,
        *,
        exec_steps: int = 32,
        forced_think_override: Optional[str] = None,
        qpos: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        body = pickle.dumps(
            {
                "session_id": self.session_id,
                "images_rgb": [np.asarray(im, dtype=np.uint8) for im in images_rgb],
                "instruction": str(instruction),
                "exec_steps": int(exec_steps),
                "forced_think_override": forced_think_override,
                "qpos": None if qpos is None else np.asarray(qpos, dtype=np.float32),
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        r = self._http.post(
            f"{self.server_url}/act",
            data=body,
            headers={"Content-Type": "application/octet-stream"},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return pickle.loads(r.content)


def evaluate_on_robotwin(
    *,
    variant: str,
    trained_ckpt: Optional[Path],
    config_path: Optional[Path],
    task_name: str,
    task_config: str,
    num_episodes: int,
    base_seed: int,
    output_dir: Path,
    exec_steps: int = 32,
    max_steps: Optional[int] = None,
    sim_root: Path = DEFAULT_SIM_ROOT,
    device: str = "cuda:0",
    think_threshold: Optional[float] = None,
    save_videos: bool = True,
    save_videos_first_n: int = 0,
    seeds_from_summary: Optional[Path] = None,
    policy_server_url: Optional[str] = None,
    session_id: Optional[str] = None,
    shard_index: int = 0,
    num_shards: int = 1,
) -> Dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if policy_server_url:
        sid = session_id or f"{task_name}_s{shard_index}_p{os.getpid()}"
        policy: EvalPolicyProtocol = RemoteEvalPolicyClient(policy_server_url, session_id=sid)
    else:
        policy = load_eval_policy(
            variant=variant,
            trained_ckpt=trained_ckpt,
            config_path=config_path,
            device=device,
            think_threshold=think_threshold,
        )

    paired_episodes: Optional[List[Tuple[int, int, str]]] = None
    if seeds_from_summary is not None:
        ref = json.loads(Path(seeds_from_summary).read_text(encoding="utf-8"))
        if ref.get("task_name") and ref["task_name"] != task_name:
            raise ValueError(f"Summary task mismatch: {ref['task_name']} vs {task_name}")
        all_eps = [
            (int(e["episode_idx"]), int(e["seed"]), str(e["instruction"]))
            for e in ref["episodes"]
        ]
        if int(num_episodes) > 0:
            all_eps = all_eps[: int(num_episodes)]
        if int(num_shards) > 1:
            paired_episodes = [row for idx, row in enumerate(all_eps) if idx % int(num_shards) == int(shard_index)]
        else:
            paired_episodes = all_eps

    task_env = create_task_env(sim_root, task_name)
    task_args = build_task_args(
        sim_root=sim_root,
        task_name=task_name,
        task_config=task_config,
        enable_depth=False,
        enable_pointcloud=False,
        render_freq=0,
    )

    episodes_summary: List[Dict[str, Any]] = []
    seed = int(base_seed)
    ep_idx = 0
    paired_pos = 0

    try:
        while True:
            if paired_episodes is not None:
                if paired_pos >= len(paired_episodes):
                    break
                ep_idx, seed, instruction = paired_episodes[paired_pos]
                paired_pos += 1
            else:
                if ep_idx >= int(num_episodes):
                    break
                # Official expert solvability check (matches RoboTwin eval_policy.py & collect_base_rollouts.py)
                with RoboTwinContext(sim_root):
                    try:
                        task_env.setup_demo(now_ep_num=ep_idx, seed=seed, is_test=True, **task_args)
                        ep_info = task_env.play_once()
                        solvable = bool(task_env.plan_success and task_env.check_success())
                        task_env.close_env(clear_cache=False)
                    except Exception:
                        try:
                            task_env.close_env(clear_cache=False)
                        except Exception:
                            pass
                        seed += 1
                        continue
                if not solvable:
                    seed += 1
                    continue
                instruction = generate_instruction(sim_root, task_name, ep_info, seed, instruction_type="seen")

            with RoboTwinContext(sim_root):
                task_env.setup_demo(now_ep_num=ep_idx, seed=seed, is_test=True, **task_args)
                if hasattr(task_env, "set_instruction"):
                    task_env.set_instruction(instruction=instruction)
            ep_max_steps = int(max_steps) if max_steps is not None else int(getattr(task_env, "step_lim", 900))
            record_this_video = bool(save_videos or (int(save_videos_first_n) > 0 and ep_idx < int(save_videos_first_n)))
            policy.reset()

            step = 0
            chunk_logs: List[Dict[str, Any]] = []
            video_frames: List[np.ndarray] = []
            t_ep0 = time.perf_counter()

            while step < ep_max_steps and not task_env.eval_success:
                obs = task_env.get_obs()
                cams = obs["observation"]
                imgs_rgb = [
                    np.asarray(cams["head_camera"]["rgb"], dtype=np.uint8),
                    np.asarray(cams["left_camera"]["rgb"], dtype=np.uint8),
                    np.asarray(cams["right_camera"]["rgb"], dtype=np.uint8),
                ]
                qpos_vec = (
                    np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
                    if isinstance(obs.get("joint_action"), dict) and "vector" in obs["joint_action"]
                    else None
                )
                pred = policy.act(imgs_rgb, instruction, exec_steps=exec_steps, qpos=qpos_vec)
                actions = pred["actions_robotwin"]
                mode = str(pred.get("mode", "action"))
                think_txt = str(pred.get("think_text", ""))
                chunk_exec_budget = int(pred.get("exec_steps", exec_steps))
                n_exec = min(chunk_exec_budget, int(actions.shape[0]), ep_max_steps - step)
                chunk_logs.append(
                    {
                        "step": step,
                        "mode": mode,
                        "exec_steps": n_exec,
                        "think_prob": float(pred.get("think_prob", 0.0)),
                        "continue_prob": float(pred.get("continue_prob", 0.0)),
                        "early_exited": bool(pred.get("early_exited", False)),
                        "elapsed_steps": int(pred.get("elapsed_steps", 0)),
                        "think_text": think_txt,
                        "latency_sec": float(pred.get("latency_sec", 0.0)),
                    }
                )

                for k in range(n_exec):
                    if record_this_video and (k % 2 == 0):
                        head = capture_head_rgb(task_env)
                        video_frames.append(_annotate_eval_frame(head, step, mode, think_txt))
                    task_env.take_action(actions[k], action_type="qpos")
                    step += 1
                    if task_env.eval_success:
                        break

            success = bool(task_env.eval_success or task_env.check_success())
            n_chunks = max(1, len(chunk_logs))
            n_trig = sum(1 for c in chunk_logs if c["mode"] == "think_trigger")
            n_pers = sum(1 for c in chunk_logs if c["mode"] == "think_persist")
            mean_lat = sum(c["latency_sec"] for c in chunk_logs) / float(n_chunks)

            tag = "SUCCESS" if success else "FAIL"
            ep_rec = {
                "episode_idx": ep_idx,
                "seed": seed,
                "task_name": task_name,
                "task_config": task_config,
                "instruction": instruction,
                "success": success,
                "total_steps": step,
                "num_chunks": len(chunk_logs),
                "think_triggers": n_trig,
                "think_persisted_chunks": n_pers,
                "think_trigger_rate": round(n_trig / float(n_chunks), 4),
                "mean_chunk_latency_sec": round(mean_lat, 4),
                "wall_sec": round(time.perf_counter() - t_ep0, 2),
                "chunks": chunk_logs,
            }
            episodes_summary.append(ep_rec)

            if record_this_video and video_frames:
                mp4_path = output_dir / f"{task_name}_{task_config}_ep{ep_idx:03d}_seed{seed}_{tag}.mp4"
                imageio.mimsave(str(mp4_path), video_frames, fps=15)

            print(
                f"  [Eval:{variant}|{task_name}:{task_config}] ep{ep_idx:03d} seed={seed} -> {tag} "
                f"| steps={step} | trig={n_trig} pers={n_pers} | lat={mean_lat:.3f}s",
                flush=True,
            )
            task_env.close_env(clear_cache=False)
            if paired_episodes is None:
                ep_idx += 1
                seed += 1
    finally:
        try:
            task_env.close_env(clear_cache=True)
        except Exception:
            pass

    episodes_summary.sort(key=lambda e: int(e["episode_idx"]))
    n_ok = sum(1 for e in episodes_summary if e["success"])
    total_chunks = sum(max(1, e["num_chunks"]) for e in episodes_summary)
    summary = {
        "variant": variant,
        "trained_ckpt": str(trained_ckpt) if trained_ckpt else None,
        "task_name": task_name,
        "task_config": task_config,
        "think_threshold": think_threshold,
        "seeds_from_summary": str(seeds_from_summary) if seeds_from_summary else None,
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "num_episodes": len(episodes_summary),
        "num_success": n_ok,
        "success_rate": round(n_ok / max(1, len(episodes_summary)), 4),
        "total_think_triggers": sum(e["think_triggers"] for e in episodes_summary),
        "total_think_persisted": sum(e["think_persisted_chunks"] for e in episodes_summary),
        "overall_trigger_rate": round(
            sum(e["think_triggers"] for e in episodes_summary) / max(1, total_chunks), 4
        ),
        "mean_chunk_latency_sec": round(
            sum(e["mean_chunk_latency_sec"] for e in episodes_summary) / max(1, len(episodes_summary)), 4
        ),
        "episodes": episodes_summary,
    }
    shard_suffix = f"_shard{shard_index}of{num_shards}" if int(num_shards) > 1 else ""
    sum_path = output_dir / f"eval_summary_{variant}_{task_name}_{task_config}{shard_suffix}.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Eval DONE] {variant} | {task_name} ({task_config}){shard_suffix} | SR={n_ok}/{len(episodes_summary)} "
        f"({100.0 * summary['success_rate']:.1f}%) | trig_rate={summary['overall_trigger_rate']:.3f} -> {sum_path}",
        flush=True,
    )
    return summary


def merge_shard_summaries(output_dir: Path, variant: str, task_name: str, task_config: str, num_shards: int) -> Path:
    """Merge per-shard JSON summaries into one canonical `eval_summary_{variant}_{task}_{config}.json`."""
    output_dir = Path(output_dir).resolve()
    all_eps: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}
    for si in range(int(num_shards)):
        p = output_dir / f"eval_summary_{variant}_{task_name}_{task_config}_shard{si}of{num_shards}.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        if not meta:
            meta = data
        all_eps.extend(data["episodes"])
    all_eps.sort(key=lambda e: int(e["episode_idx"]))
    n_ok = sum(1 for e in all_eps if e["success"])
    total_chunks = sum(max(1, e["num_chunks"]) for e in all_eps)
    merged = {
        "variant": variant,
        "trained_ckpt": meta.get("trained_ckpt"),
        "task_name": task_name,
        "task_config": task_config,
        "think_threshold": meta.get("think_threshold"),
        "seeds_from_summary": meta.get("seeds_from_summary"),
        "num_episodes": len(all_eps),
        "num_success": n_ok,
        "success_rate": round(n_ok / max(1, len(all_eps)), 4),
        "total_think_triggers": sum(e["think_triggers"] for e in all_eps),
        "total_think_persisted": sum(e["think_persisted_chunks"] for e in all_eps),
        "overall_trigger_rate": round(
            sum(e["think_triggers"] for e in all_eps) / max(1, total_chunks), 4
        ),
        "mean_chunk_latency_sec": round(
            sum(e["mean_chunk_latency_sec"] for e in all_eps) / max(1, len(all_eps)), 4
        ),
        "episodes": all_eps,
    }
    out_path = output_dir / f"eval_summary_{variant}_{task_name}_{task_config}.json"
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Eval MERGED] {variant} | {task_name} ({task_config}) | SR={n_ok}/{len(all_eps)} "
        f"({100.0 * merged['success_rate']:.1f}%) | trig_rate={merged['overall_trigger_rate']:.3f} -> {out_path}",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified RoboTwin closed-loop evaluator for just_causal variants.")
    parser.add_argument(
        "--variant",
        choices=["base_vla", "pure_distillation", "single_step_think", "persistent_think", "dual_mode"],
        required=True,
    )
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--task-config", type=str, default="demo_clean")
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=200000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exec-steps", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--think-threshold", type=float, default=None)
    parser.add_argument("--no-videos", action="store_true", default=False)
    parser.add_argument("--save-videos-first-n", type=int, default=0)
    parser.add_argument("--seeds-from-summary", type=Path, default=None)
    parser.add_argument("--policy-server-url", type=str, default=None)
    parser.add_argument("--session-id", type=str, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-shards", action="store_true", default=False)
    args = parser.parse_args()

    if args.merge_shards:
        merge_shard_summaries(args.output_dir, args.variant, args.task, args.task_config, args.num_shards)
        return

    evaluate_on_robotwin(
        variant=args.variant,
        trained_ckpt=args.ckpt,
        config_path=args.config,
        task_name=args.task,
        task_config=args.task_config,
        num_episodes=args.num_episodes,
        base_seed=args.base_seed,
        output_dir=args.output_dir,
        exec_steps=args.exec_steps,
        max_steps=args.max_steps,
        device=args.device,
        think_threshold=args.think_threshold,
        save_videos=not args.no_videos,
        save_videos_first_n=args.save_videos_first_n,
        seeds_from_summary=args.seeds_from_summary,
        policy_server_url=args.policy_server_url,
        session_id=args.session_id,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    main()
