"""Deterministically replay Step 1 Base VLA `*_SUCCESS` traces to capture 100% lossless RAW SAPIEN RGB.

Eliminates the H.264 MP4 vs RAW SAPIEN RGB domain shortcut between `base_success_rollout` (previously
decoded from `.mp4`) and `rua_causal_prevention` / live closed-loop `eval_robotwin.py` (uncompressed
SAPIEN `uint8` RGB buffers). Strictly read-only on `step1_rollout/`; writes compact `.pt` episodes
into `<output_dir>/episodes/` with identical schema to `build_causal_dataset.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

from etude.sim.robotwin_env import (
    RoboTwinContext,
    build_task_args,
    capture_3cam_rgb,
    create_task_env,
)
from etude.vla_train.just_causal.common.tokens import robotwin_actions_to_vlact_wrap

ETUDE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SIM_ROOT = ETUDE_ROOT / "simulators/RoboTwin/simulator"


def _resize_wh(img: np.ndarray, target_wh: Tuple[int, int] = (280, 210)) -> np.ndarray:
    tw, th = int(target_wh[0]), int(target_wh[1])
    if img.shape[1] == tw and img.shape[0] == th:
        return img.copy()
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)


def _replay_worker(
    worker_label: str,
    ep_dirs: List[str],
    episodes_out_dir: str,
    sim_root: str,
    target_wh: Tuple[int, int],
) -> List[Dict[str, Any]]:
    sim_root_p = Path(sim_root).resolve()
    out_dir_p = Path(episodes_out_dir).resolve()
    out_dir_p.mkdir(parents=True, exist_ok=True)

    # Group episodes by task_name so each worker reuses its RoboTwin env instance cleanly
    by_task: Dict[str, List[Path]] = {}
    for s in ep_dirs:
        p = Path(s)
        tr = torch.load(p / "replay_trace.pt", map_location="cpu", weights_only=False)
        tname = str(tr["task_name"])
        by_task.setdefault(tname, []).append(p)

    results: List[Dict[str, Any]] = []
    for task_name, task_eps in by_task.items():
        task_env = create_task_env(sim_root_p, task_name)
        task_args_cache: Dict[str, Dict[str, Any]] = {}
        try:
            for ep_dir in task_eps:
                t0 = time.perf_counter()
                tr = torch.load(ep_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
                if not bool(tr.get("success", False)):
                    continue
                seed = int(tr["seed"])
                instruction = str(tr["instruction"])
                task_config = str(tr.get("task_config", "demo_clean"))
                actions_rt = np.asarray(tr["executed_actions"], dtype=np.float32)
                n_steps = int(actions_rt.shape[0])
                if n_steps < 4:
                    continue

                if task_config not in task_args_cache:
                    task_args_cache[task_config] = build_task_args(
                        sim_root=sim_root_p,
                        task_name=task_name,
                        task_config=task_config,
                        enable_depth=False,
                        enable_pointcloud=False,
                        render_freq=0,
                    )

                with RoboTwinContext(sim_root_p):
                    task_env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **task_args_cache[task_config])
                    if hasattr(task_env, "set_instruction"):
                        task_env.set_instruction(instruction=instruction)

                    tw, th = int(target_wh[0]), int(target_wh[1])
                    head_arr = np.empty((n_steps, th, tw, 3), dtype=np.uint8)
                    left_arr = np.empty((n_steps, th, tw, 3), dtype=np.uint8)
                    right_arr = np.empty((n_steps, th, tw, 3), dtype=np.uint8)
                    obs_state_arr = np.empty((n_steps, actions_rt.shape[1]), dtype=np.float32)

                    for t in range(n_steps):
                        h_rgb, l_rgb, r_rgb = capture_3cam_rgb(task_env)
                        head_arr[t] = _resize_wh(h_rgb, target_wh)
                        left_arr[t] = _resize_wh(l_rgb, target_wh)
                        right_arr[t] = _resize_wh(r_rgb, target_wh)
                        left_q = list(task_env.robot.get_left_arm_jointState())
                        right_q = list(task_env.robot.get_right_arm_jointState())
                        obs_state_arr[t] = np.asarray(left_q + right_q, dtype=np.float32)[: actions_rt.shape[1]]
                        task_env.take_action(actions_rt[t], action_type="qpos")

                    replay_ok = bool(task_env.eval_success or task_env.check_success())
                    task_env.close_env(clear_cache=False)

                actions_vlact = robotwin_actions_to_vlact_wrap(actions_rt)
                ep_id = f"base_success__{ep_dir.name}"
                ep_pt = (out_dir_p / f"{ep_id}.pt").resolve()
                torch.save(
                    {
                        "episode_id": ep_id,
                        "source": "base_success_rollout",
                        "task_name": task_name,
                        "seed": seed,
                        "instruction": instruction,
                        "num_frames": n_steps,
                        "head_rgb": head_arr,
                        "left_rgb": left_arr,
                        "right_rgb": right_arr,
                        "action_vlact": actions_vlact,
                        "action_robotwin": actions_rt,
                        "obs_state_robotwin": obs_state_arr,
                        "think_sentence": None,
                        "think_variants": [],
                        "descriptive_think": None,
                        "raw_lossless_rgb": True,
                        "replay_verified_success": replay_ok,
                    },
                    ep_pt,
                )
                dt = round(time.perf_counter() - t0, 1)
                print(
                    f"  [RawReplay {worker_label}] {ep_id} | frames={n_steps} | ok={replay_ok} | {dt}s",
                    flush=True,
                )
                results.append(
                    {
                        "episode_id": ep_id,
                        "episode_pt": str(ep_pt),
                        "task_name": task_name,
                        "seed": seed,
                        "num_frames": n_steps,
                        "replay_verified_success": replay_ok,
                    }
                )
        finally:
            try:
                task_env.close_env(clear_cache=True)
            except Exception:
                pass
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Step 1 SUCCESS traces to lossless RAW SAPIEN RGB .pt episodes.")
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--sim-root", type=Path, default=DEFAULT_SIM_ROOT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ep_dirs = sorted(
        str(p.parent) for p in Path(args.rollout_root).resolve().rglob("replay_trace.pt")
        if "_SUCCESS" in p.parent.name
    )
    if not ep_dirs:
        raise FileNotFoundError(f"No *_SUCCESS replay_trace.pt found under {args.rollout_root}")
    if int(args.num_shards) > 1:
        ep_dirs = [d for i, d in enumerate(ep_dirs) if i % int(args.num_shards) == int(args.shard_index)]

    n_workers = min(max(1, int(args.workers)), len(ep_dirs))
    shards: List[List[str]] = [[] for _ in range(n_workers)]
    for i, ep in enumerate(ep_dirs):
        shards[i % n_workers].append(ep)

    episodes_out_dir = Path(args.output_dir).resolve() / "episodes"
    episodes_out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[RawReplay] Shard {args.shard_index}/{args.num_shards}: replaying {len(ep_dirs)} *_SUCCESS episodes "
        f"with {n_workers} workers...",
        flush=True,
    )

    all_rows: List[Dict[str, Any]] = []
    if n_workers == 1:
        all_rows.extend(_replay_worker(f"S{args.shard_index}W0", shards[0], str(episodes_out_dir), str(args.sim_root), (280, 210)))
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as pool:
            futs = [
                pool.submit(
                    _replay_worker, f"S{args.shard_index}W{i}", shards[i], str(episodes_out_dir), str(args.sim_root), (280, 210)
                )
                for i in range(n_workers)
            ]
            for f in futs:
                all_rows.extend(f.result())

    all_rows.sort(key=lambda r: r["episode_id"])
    n_ok = sum(1 for r in all_rows if r["replay_verified_success"])
    rep_path = Path(args.output_dir).resolve() / f"raw_replay_report_s{args.shard_index}.json"
    rep_path.write_text(
        json.dumps(
            {
                "shard_index": int(args.shard_index),
                "num_shards": int(args.num_shards),
                "total": len(all_rows),
                "verified_success": n_ok,
                "wall_sec": round(time.perf_counter() - t0, 1),
                "episodes": all_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[RawReplay DONE] Shard {args.shard_index}/{args.num_shards}: {len(all_rows)} episodes "
        f"({n_ok}/{len(all_rows)} verified success) in {time.perf_counter()-t0:.1f}s -> {rep_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
