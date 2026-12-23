"""Build unified fast-loading causal VLA training dataset manifest from:
  1. Pass-2-verified `causal_prevention` golden rescues (`rescue_traj.pt` + `think_index.json`)
  2. Base successful trajectories (Step 1 `*_SUCCESS` rollouts and/or official LeRobot v2.1 RoboTwin demos)

Every episode is cached as a compact resized `(N, 210, 280, 3)` uint8 3-camera + `(N, 14)` float32 action `.pt`
under `<output_dir>/episodes/` so all 3 training variants (`pure_distillation`, `single_step_think`,
`persistent_think`) read the EXACT same train/val split at high throughput without video decoding overhead.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from etude.vla_train.just_causal.common.tokens import (
    DEFAULT_IMAGE_BUCKETS,
    robotwin_actions_to_vlact_wrap,
)


def _resize_video_array(frames: np.ndarray, target_wh: Tuple[int, int] = (280, 210)) -> np.ndarray:
    arr = np.asarray(frames, dtype=np.uint8)
    tw, th = int(target_wh[0]), int(target_wh[1])
    if arr.shape[1] == th and arr.shape[2] == tw:
        return arr.copy()
    out = np.empty((arr.shape[0], th, tw, 3), dtype=np.uint8)
    for i in range(arr.shape[0]):
        out[i] = cv2.resize(arr[i], (tw, th), interpolation=cv2.INTER_AREA)
    return out


def _read_mp4_frames(video_path: Path, target_wh: Tuple[int, int] = (280, 210)) -> np.ndarray:
    reader = imageio.get_reader(str(video_path), "ffmpeg")
    frames: List[np.ndarray] = []
    tw, th = int(target_wh[0]), int(target_wh[1])
    try:
        for fr in reader:
            img = np.asarray(fr, dtype=np.uint8)
            if img.shape[1] != tw or img.shape[0] != th:
                img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            frames.append(img)
    finally:
        reader.close()
    return np.stack(frames, axis=0) if frames else np.zeros((0, th, tw, 3), dtype=np.uint8)


def _extract_valid_think_variants(think_entry: Dict[str, Any]) -> List[str]:
    """Extract all valid `<think>...</think>` variants from an index entry (supports K>=1 and legacy entries)."""
    raw_variants = think_entry.get("think_variants")
    variants: List[str] = []
    if isinstance(raw_variants, list):
        for v in raw_variants:
            s = str(v or "").strip()
            if s:
                variants.append(s)
    if not variants:
        single = str(think_entry.get("think_sentence") or "").strip()
        if single:
            variants.append(single)
    return variants


def _pack_rescue_episode(
    *,
    think_entry: Dict[str, Any],
    episodes_out_dir: Path,
    target_wh: Tuple[int, int] = (280, 210),
) -> Optional[Dict[str, Any]]:
    traj_path = Path(think_entry["traj_path"])
    if not traj_path.is_file():
        return None
    think_variants = _extract_valid_think_variants(think_entry)
    if not think_entry.get("think_valid") or not think_variants:
        return None

    raw = torch.load(traj_path, map_location="cpu", weights_only=False)
    actions_rt = np.asarray(raw["action"], dtype=np.float32)  # (N, 14) LeRobot/RoboTwin order
    num_frames = int(actions_rt.shape[0])
    if num_frames < 4:
        return None

    head = _resize_video_array(raw["head_rgb"][:num_frames], target_wh)
    left = _resize_video_array(raw["left_rgb"][:num_frames], target_wh)
    right = _resize_video_array(raw["right_rgb"][:num_frames], target_wh)
    actions_vlact = robotwin_actions_to_vlact_wrap(actions_rt)

    ep_id = f"rua_causal__{think_entry['episode_name']}"
    ep_pt = (episodes_out_dir / f"{ep_id}.pt").resolve()
    torch.save(
        {
            "episode_id": ep_id,
            "source": "rua_causal_prevention",
            "task_name": str(think_entry["task_name"]),
            "seed": int(think_entry["seed"]),
            "instruction": str(think_entry["instruction"]),
            "num_frames": num_frames,
            "head_rgb": head,
            "left_rgb": left,
            "right_rgb": right,
            "action_vlact": actions_vlact,
            "action_robotwin": actions_rt,
            "think_sentence": think_variants[0],
            "think_variants": think_variants,
            "descriptive_think": think_entry.get("descriptive_think"),
            "t_start": int(think_entry.get("t_start", 0)),
            "clean_steps": int(think_entry.get("clean_steps", 0)),
        },
        ep_pt,
    )
    return {
        "episode_id": ep_id,
        "episode_pt": str(ep_pt),
        "source": "rua_causal_prevention",
        "is_rescue": True,
        "task_name": str(think_entry["task_name"]),
        "seed": int(think_entry["seed"]),
        "instruction": str(think_entry["instruction"]),
        "num_frames": num_frames,
        "think_sentence": think_variants[0],
        "think_variants": think_variants,
        "num_think_variants": len(think_variants),
        "descriptive_think": think_entry.get("descriptive_think"),
        "failure_mechanism": think_entry.get("failure_mechanism"),
    }


def _discover_step1_success_dirs(rollout_dirs: Sequence[Path]) -> List[Path]:
    found: List[Path] = []
    for root in rollout_dirs:
        root = Path(root).resolve()
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("replay_trace.pt")):
            ep_dir = p.parent
            if "_SUCCESS" in ep_dir.name:
                found.append(ep_dir)
    return found


def _pack_step1_success_episode(
    *,
    ep_dir: Path,
    episodes_out_dir: Path,
    target_wh: Tuple[int, int] = (280, 210),
) -> Optional[Dict[str, Any]]:
    trace_path = ep_dir / "replay_trace.pt"
    head_mp4 = ep_dir / "full_video.mp4"
    left_mp4 = ep_dir / "left_wrist_video.mp4"
    right_mp4 = ep_dir / "right_wrist_video.mp4"
    if not (trace_path.is_file() and head_mp4.is_file() and left_mp4.is_file() and right_mp4.is_file()):
        return None

    trace = torch.load(trace_path, map_location="cpu", weights_only=False)
    if not bool(trace.get("success", False)):
        return None

    actions_rt = np.asarray(trace["executed_actions"], dtype=np.float32)  # (T, 14)
    if actions_rt.ndim != 2 or actions_rt.shape[0] < 4:
        return None

    head = _read_mp4_frames(head_mp4, target_wh)
    left = _read_mp4_frames(left_mp4, target_wh)
    right = _read_mp4_frames(right_mp4, target_wh)
    # Videos have T+1 frames (initial frame + post-step frames); align obs[t] -> action[t] over T steps
    n = min(actions_rt.shape[0], head.shape[0], left.shape[0], right.shape[0])
    if n < 4:
        return None

    head = head[:n]
    left = left[:n]
    right = right[:n]
    actions_rt = actions_rt[:n]
    actions_vlact = robotwin_actions_to_vlact_wrap(actions_rt)

    ep_id = f"base_success__{ep_dir.name}"
    ep_pt = (episodes_out_dir / f"{ep_id}.pt").resolve()
    torch.save(
        {
            "episode_id": ep_id,
            "source": "base_success_rollout",
            "task_name": str(trace["task_name"]),
            "seed": int(trace["seed"]),
            "instruction": str(trace["instruction"]),
            "num_frames": int(n),
            "head_rgb": head,
            "left_rgb": left,
            "right_rgb": right,
            "action_vlact": actions_vlact,
            "action_robotwin": actions_rt,
            "think_sentence": None,
            "think_variants": [],
            "descriptive_think": None,
        },
        ep_pt,
    )
    return {
        "episode_id": ep_id,
        "episode_pt": str(ep_pt),
        "source": "base_success_rollout",
        "is_rescue": False,
        "task_name": str(trace["task_name"]),
        "seed": int(trace["seed"]),
        "instruction": str(trace["instruction"]),
        "num_frames": int(n),
        "think_sentence": None,
        "think_variants": [],
        "descriptive_think": None,
    }


def _pack_lerobot_demo_episodes(
    *,
    lerobot_dir: Path,
    task_substrings: Sequence[str],
    max_episodes_per_task: int,
    episodes_out_dir: Path,
    target_wh: Tuple[int, int] = (280, 210),
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Optionally import matching official RoboTwin LeRobot v2.1 demos as anti-forgetting base data."""
    import pyarrow.parquet as pq

    lerobot_dir = Path(lerobot_dir).resolve()
    meta_dir = lerobot_dir / "meta"
    if not (meta_dir / "tasks.jsonl").is_file() or not (meta_dir / "episodes.jsonl").is_file():
        return []

    task_map: Dict[int, str] = {}
    with open(meta_dir / "tasks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                task_map[int(rec["task_index"])] = str(rec["task"])

    substrings = [s.lower().strip() for s in task_substrings if s.strip()]
    matched_eps: Dict[str, List[Dict[str, Any]]] = {s: [] for s in substrings}
    with open(meta_dir / "episodes.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ep = json.loads(line)
            tasks_list = ep.get("tasks") or []
            desc = " ".join(str(t) for t in tasks_list).lower()
            for sub in substrings:
                if sub in desc:
                    matched_eps[sub].append(ep)
                    break

    info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    chunk_size = int(info.get("chunks_size", 1000))
    rng = random.Random(int(seed))
    packed: List[Dict[str, Any]] = []

    for sub, ep_list in matched_eps.items():
        rng.shuffle(ep_list)
        chosen = ep_list[: int(max_episodes_per_task)]
        for ep in chosen:
            ep_idx = int(ep["episode_index"])
            chunk_idx = ep_idx // chunk_size
            pq_path = lerobot_dir / f"data/chunk-{chunk_idx:03d}/episode_{ep_idx:06d}.parquet"
            v_head = lerobot_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.cam_high/episode_{ep_idx:06d}.mp4"
            v_left = lerobot_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.cam_left_wrist/episode_{ep_idx:06d}.mp4"
            v_right = lerobot_dir / f"videos/chunk-{chunk_idx:03d}/observation.images.cam_right_wrist/episode_{ep_idx:06d}.mp4"
            if not (pq_path.is_file() and v_head.is_file() and v_left.is_file() and v_right.is_file()):
                continue
            tbl = pq.read_table(pq_path, columns=["action", "task_index"])
            actions_rt = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
            task_idx = int(tbl["task_index"].to_pylist()[0])
            instr = task_map.get(task_idx) or (str(ep["tasks"][0]) if ep.get("tasks") else "")
            head = _read_mp4_frames(v_head, target_wh)
            left = _read_mp4_frames(v_left, target_wh)
            right = _read_mp4_frames(v_right, target_wh)
            n = min(actions_rt.shape[0], head.shape[0], left.shape[0], right.shape[0])
            if n < 4:
                continue
            ep_id = f"lerobot_demo__ep{ep_idx:06d}"
            ep_pt = (episodes_out_dir / f"{ep_id}.pt").resolve()
            torch.save(
                {
                    "episode_id": ep_id,
                    "source": "lerobot_official_demo",
                    "task_name": sub,
                    "seed": ep_idx,
                    "instruction": instr,
                    "num_frames": int(n),
                    "head_rgb": head[:n],
                    "left_rgb": left[:n],
                    "right_rgb": right[:n],
                    "action_vlact": robotwin_actions_to_vlact_wrap(actions_rt[:n]),
                    "action_robotwin": actions_rt[:n],
                    "think_sentence": None,
                    "descriptive_think": None,
                },
                ep_pt,
            )
            packed.append(
                {
                    "episode_id": ep_id,
                    "episode_pt": str(ep_pt),
                    "source": "lerobot_official_demo",
                    "is_rescue": False,
                    "task_name": sub,
                    "seed": ep_idx,
                    "instruction": instr,
                    "num_frames": int(n),
                    "think_sentence": None,
                    "descriptive_think": None,
                }
            )
    return packed


def build_causal_dataset(
    *,
    think_index_path: Path,
    output_dir: Path,
    rollout_dirs: Sequence[Path] = (),
    lerobot_dir: Optional[Path] = None,
    lerobot_task_substrings: Sequence[str] = (),
    lerobot_max_per_task: int = 50,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    target_wh = DEFAULT_IMAGE_BUCKETS[1]  # (280, 210) for 4:3 RoboTwin cameras

    think_idx = json.loads(Path(think_index_path).read_text(encoding="utf-8"))
    all_eps: List[Dict[str, Any]] = []

    # 1. Pack golden RUA causal_prevention trajectories
    for entry in think_idx.get("entries", []):
        rec = _pack_rescue_episode(think_entry=entry, episodes_out_dir=episodes_dir, target_wh=target_wh)
        if rec is not None:
            all_eps.append(rec)

    # 2. Pack Base VLA Step 1 successful trajectories
    for ep_dir in _discover_step1_success_dirs(rollout_dirs):
        rec = _pack_step1_success_episode(ep_dir=ep_dir, episodes_out_dir=episodes_dir, target_wh=target_wh)
        if rec is not None:
            all_eps.append(rec)

    # 3. Optionally pack official LeRobot v2.1 demos
    if lerobot_dir is not None and lerobot_task_substrings:
        all_eps.extend(
            _pack_lerobot_demo_episodes(
                lerobot_dir=lerobot_dir,
                task_substrings=lerobot_task_substrings,
                max_episodes_per_task=lerobot_max_per_task,
                episodes_out_dir=episodes_dir,
                target_wh=target_wh,
                seed=seed,
            )
        )

    # Deterministic stratified train/val split by (is_rescue, task_name)
    rng = random.Random(int(seed))
    buckets: Dict[Tuple[bool, str], List[Dict[str, Any]]] = {}
    for ep in all_eps:
        buckets.setdefault((bool(ep["is_rescue"]), str(ep["task_name"])), []).append(ep)

    for grp in buckets.values():
        rng.shuffle(grp)
        n_val = max(1, int(round(len(grp) * float(val_ratio)))) if len(grp) >= 5 and val_ratio > 0 else 0
        for i, ep in enumerate(grp):
            ep["split"] = "val" if i < n_val else "train"

    all_eps.sort(key=lambda x: (x["split"], not x["is_rescue"], x["task_name"], x["episode_id"]))
    manifest = {
        "target_wh": list(target_wh),
        "val_ratio": float(val_ratio),
        "seed": int(seed),
        "total_episodes": len(all_eps),
        "num_rescue_episodes": sum(1 for e in all_eps if e["is_rescue"]),
        "num_base_demo_episodes": sum(1 for e in all_eps if not e["is_rescue"]),
        "total_think_variants": sum(len(e.get("think_variants") or []) for e in all_eps if e["is_rescue"]),
        "num_train_episodes": sum(1 for e in all_eps if e["split"] == "train"),
        "num_val_episodes": sum(1 for e in all_eps if e["split"] == "val"),
        "total_frames": sum(int(e["num_frames"]) for e in all_eps),
        "episodes": all_eps,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[BuildDataset DONE] total={manifest['total_episodes']} "
        f"(rescue={manifest['num_rescue_episodes']}, base={manifest['num_base_demo_episodes']} | "
        f"train={manifest['num_train_episodes']}, val={manifest['num_val_episodes']}) -> {manifest_path}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build unified fast-loading causal VLA dataset manifest.")
    parser.add_argument("--think-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rollout-dirs", nargs="*", type=Path, default=[])
    parser.add_argument("--lerobot-dir", type=Path, default=None)
    parser.add_argument("--lerobot-tasks", nargs="*", type=str, default=[])
    parser.add_argument("--lerobot-max-per-task", type=int, default=50)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_causal_dataset(
        think_index_path=args.think_index,
        output_dir=args.output_dir,
        rollout_dirs=args.rollout_dirs,
        lerobot_dir=args.lerobot_dir,
        lerobot_task_substrings=args.lerobot_tasks,
        lerobot_max_per_task=args.lerobot_max_per_task,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
