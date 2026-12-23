"""Deterministic silent prefix replay verifier for RoboTwin 2.0 archives.

Resets to `seed`, replays `executed_actions[:t_target]` silently (zero intermediate rendering),
enables RGB-D rendering ONLY at `t_target`, and compares replayed qpos, actor poses, and RGB
against the recorded original rollout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ETUDE_ROOT = Path(__file__).resolve().parents[3]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))

from etude.sim import silent_replay_prefix


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    q1 = q1 / max(np.linalg.norm(q1), 1e-12)
    q2 = q2 / max(np.linalg.norm(q2), 1e-12)
    dot = float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))
    return float(math.degrees(2.0 * math.acos(dot)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify deterministic silent replay of a recorded episode")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument("--episode-dir", type=str, required=True)
    parser.add_argument("--t-target", type=int, default=None, help="Target step (default: first_trigger.t_now or midpoint)")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.etude_root).resolve()
    sim_root = root / "simulators" / "RoboTwin" / "simulator"
    ep_dir = Path(args.episode_dir).resolve()

    trace = torch.load(ep_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
    snapshots = trace["chunk_snapshots"]
    snap_by_step = {int(s["step"]): s for s in snapshots}

    if args.t_target is not None:
        t_target = int(args.t_target)
    elif trace.get("first_trigger") is not None and trace["first_trigger"].get("triggered"):
        t_target = int(trace["first_trigger"]["t_now"])
    else:
        avail = sorted(snap_by_step.keys())
        t_target = avail[len(avail) // 2]

    # Snap to nearest recorded snapshot step if exact step not in snapshots
    if t_target not in snap_by_step:
        t_target = min(snap_by_step.keys(), key=lambda s: abs(s - t_target))
    ref_snap = snap_by_step[t_target]

    print(
        f"[VerifyReplay] episode={ep_dir.name} | seed={trace['seed']} | "
        f"replaying silently to t_target={t_target} / {trace['total_steps']}...",
        flush=True,
    )

    task_env, obs, replay_snap, timings = silent_replay_prefix(
        sim_root=sim_root,
        task_name=str(trace["task_name"]),
        seed=int(trace["seed"]),
        executed_actions=trace["executed_actions"],
        t_target=t_target,
        task_config=str(trace["task_config"]),
        enable_depth_at_target=True,
    )
    task_env.close_env(clear_cache=True)

    # 1. Compare 14-D qpos
    q_ref = np.asarray(ref_snap["qpos"], dtype=np.float64)
    q_rep = np.asarray(replay_snap["qpos"], dtype=np.float64)
    q_abs_diff = np.abs(q_rep - q_ref)
    max_qpos_err = float(q_abs_diff.max())
    mean_qpos_err = float(q_abs_diff.mean())

    # 2. Compare actor poses (position mm + quaternion angle deg)
    actor_errors: Dict[str, Dict[str, float]] = {}
    for name, pose_ref in ref_snap["actor_poses"].items():
        if name in replay_snap["actor_poses"]:
            pose_rep = replay_snap["actor_poses"][name]
            pos_err_mm = float(np.linalg.norm(pose_rep[:3] - pose_ref[:3]) * 1000.0)
            rot_err_deg = _quat_angle_deg(pose_ref[3:], pose_rep[3:])
            actor_errors[name] = {
                "pos_err_mm": round(pos_err_mm, 6),
                "rot_err_deg": round(rot_err_deg, 6),
                "ref_xyz": [round(float(x), 5) for x in pose_ref[:3]],
                "rep_xyz": [round(float(x), 5) for x in pose_rep[:3]],
            }

    # 3. Compare Head RGB vs original snapshot (and vs mp4 frame)
    rgb_ref = np.asarray(ref_snap["head_rgb"], dtype=np.uint8)
    rgb_rep = np.asarray(obs["observation"]["head_camera"]["rgb"], dtype=np.uint8)
    rgb_abs_diff = np.abs(rgb_rep.astype(np.float32) - rgb_ref.astype(np.float32))
    rgb_mae = float(rgb_abs_diff.mean())
    rgb_max_diff = float(rgb_abs_diff.max())
    rgb_exact_pixel_ratio = float((rgb_abs_diff == 0).mean())

    # Compare also against decoded mp4 frame at t_target
    cap = cv2.VideoCapture(str(ep_dir / "full_video.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, t_target)
    ok, bgr_mp4 = cap.read()
    cap.release()
    mp4_rgb_mae = None
    if ok:
        rgb_mp4 = cv2.cvtColor(bgr_mp4, cv2.COLOR_BGR2RGB)
        mp4_rgb_mae = float(np.abs(rgb_rep.astype(np.float32) - rgb_mp4.astype(np.float32)).mean())

    # 4. Validate depth maps at t_target
    depth_report: Dict[str, Any] = {}
    for cam in ("head_camera", "left_camera", "right_camera"):
        if cam in obs["observation"] and "depth" in obs["observation"][cam]:
            d = np.asarray(obs["observation"][cam]["depth"], dtype=np.float32)
            finite = np.isfinite(d) & (d > 0)
            depth_report[cam] = {
                "shape": list(d.shape),
                "finite_pos_ratio": round(float(finite.mean()), 4),
                "min_val": round(float(d[finite].min()), 4) if finite.any() else None,
                "max_val": round(float(d[finite].max()), 4) if finite.any() else None,
            }

    # Save visual comparison figure
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), dpi=130)
    axes[0].imshow(rgb_ref)
    axes[0].set_title(f"Original (step={t_target})")
    axes[1].imshow(rgb_rep)
    axes[1].set_title(f"Silent Replay (step={t_target})")
    axes[2].imshow(np.clip(rgb_abs_diff * 10.0, 0, 255).astype(np.uint8))
    axes[2].set_title(f"10x |Diff| (MAE={rgb_mae:.4f})")
    head_depth = obs["observation"]["head_camera"].get("depth")
    if head_depth is not None:
        axes[3].imshow(head_depth, cmap="viridis")
        axes[3].set_title("Replayed Head Depth")
    else:
        axes[3].set_title("No Depth")
    for ax in axes:
        ax.axis("off")
    cmp_png = ep_dir / f"replay_verify_step{t_target}.png"
    fig.savefig(cmp_png, bbox_inches="tight")
    plt.close(fig)

    report = {
        "episode_dir": str(ep_dir),
        "task_name": str(trace["task_name"]),
        "seed": int(trace["seed"]),
        "t_target": int(t_target),
        "total_episode_steps": int(trace["total_steps"]),
        "max_qpos_err_rad": max_qpos_err,
        "mean_qpos_err_rad": mean_qpos_err,
        "actor_pose_errors": actor_errors,
        "head_rgb_mae_vs_snapshot": rgb_mae,
        "head_rgb_max_diff_vs_snapshot": rgb_max_diff,
        "head_rgb_exact_pixel_ratio": rgb_exact_pixel_ratio,
        "head_rgb_mae_vs_mp4": mp4_rgb_mae,
        "depth_at_target": depth_report,
        "timings": {k: round(v, 3) if isinstance(v, float) else v for k, v in timings.items()},
        "comparison_png": str(cmp_png),
    }

    out_json = Path(args.out_json) if args.out_json else (ep_dir / f"replay_verify_step{t_target}.json")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
