"""Pass 2 Clean Contiguous Recorder, Data Integrity Hard Gate, and Rescue Preview Video Renderer.

Replays the pruned clean action stack from a freshly reconstructed takeover state using cached cuRobo
joint trajectories at a continuous sampling cadence, capturing 3-camera RGB
and 14-D PD `drive_target` vectors in-memory (matching official RoboTwin `collect_data.py` Pass 2
and `VLAct` LeRobot v2.1 temporal alignment).
"""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from .sim_harness import PrivilegedSimHarness, build_primitive_action, control_length, control_slice
from .scene_introspect import get_scene_state_summary
from .trajectory_quality import SAMPLED_MOVES, inspect_primitive_quality, object_motion_state, pending_release, preceding_placement


def _get_robot_arm_joint_limits(task_env: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Dynamically read active arm joint limits from RoboTwin robot articulation (100% embodiment-agnostic)."""
    lows: List[float] = []
    highs: List[float] = []
    for joint_list in (task_env.robot.left_arm_joints, task_env.robot.right_arm_joints):
        for j in joint_list:
            lim = np.asarray(j.get_limits(), dtype=np.float64)
            if lim.ndim == 2 and lim.shape[0] >= 1 and lim.shape[1] >= 2:
                lo, hi = float(lim[0, 0]), float(lim[0, 1])
            elif lim.ndim == 1 and lim.shape[0] >= 2:
                lo, hi = float(lim[0]), float(lim[1])
            else:
                lo, hi = -2.0 * np.pi, 2.0 * np.pi
            lows.append(lo)
            highs.append(hi)
    return np.asarray(lows, dtype=np.float64), np.asarray(highs, dtype=np.float64)


def record_clean_pass(
    harness: PrivilegedSimHarness,
    save_freq: int = 15,
    save_traj_path: Optional[Path] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Record Pass 2 from the reconstructed takeover state and apply the integrity gate."""
    if harness.task_env is None or not harness.checkpoints:
        return {"ok": False, "error": "No active episode loaded."}
    if not harness.clean_stack:
        return {"ok": False, "error": "Clean action stack is empty; nothing to record."}
    if save_freq < 1:
        return {"ok": False, "error": "save_freq must be positive."}

    t0 = time.perf_counter()
    fresh_reset_sec = harness.fresh_reset_to_t_start()
    env = harness.task_env

    # Assemble contiguous cached cuRobo paths from pruned clean_stack ONLY
    all_left: List[Any] = []
    all_right: List[Any] = []
    for entry in harness.clean_stack:
        all_left.extend(deepcopy(entry.cached_left_paths))
        all_right.extend(deepcopy(entry.cached_right_paths))

    quality_failures: List[Dict[str, Any]] = []
    frame_sim_steps: List[int] = []
    sample_stride = int(save_freq)

    def _execute_pass2_once() -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], Optional[str], bool, bool, bool]:
        env.need_plan = False
        env.left_joint_path = deepcopy(all_left)
        env.right_joint_path = deepcopy(all_right)
        env.left_cnt = 0
        env.right_cnt = 0
        env.plan_success = True
        env.eval_success = False
        env.save_data = False
        env.FRAME_IDX = 0

        h_frames: List[np.ndarray] = []
        l_frames: List[np.ndarray] = []
        r_frames: List[np.ndarray] = []
        j_vecs: List[np.ndarray] = []

        take_dense_action = env.take_dense_action
        sim_step = 0
        replayed_entries = []

        def capture_frame() -> None:
            obs = env.get_obs()
            cam_obs = obs["observation"]
            h_frames.append(np.asarray(cam_obs["head_camera"]["rgb"], dtype=np.uint8).copy())
            l_frames.append(np.asarray(cam_obs["left_camera"]["rgb"], dtype=np.uint8).copy())
            r_frames.append(np.asarray(cam_obs["right_camera"]["rgb"], dtype=np.uint8).copy())
            vec = np.asarray(obs["joint_action"]["vector"], dtype=np.float32).copy()
            j_vecs.append(vec)
            frame_sim_steps.append(sim_step)

        err: Optional[str] = None
        try:
            capture_frame()
            for entry in harness.clean_stack:
                act_tuple, build_err = build_primitive_action(env, harness.objects, entry.tool_name, entry.args)
                if build_err is not None or act_tuple is None:
                    err = f"Pass 2 build failed at step {entry.step_idx} ({entry.tool_name}): {build_err}"
                    break
                arm = str(entry.args["arm"])
                before = object_motion_state(env, harness.objects, arm)
                phases = []
                phase_index = 0

                def replay_dense(control_seq: Dict[str, Any], save_freq: int = -1) -> bool:
                    nonlocal sim_step, phase_index
                    native = act_tuple[1][phase_index]
                    phase_index += 1
                    gripper_action = native.action == "gripper"
                    closing = gripper_action and native.target_gripper_pos < 0.5
                    releasing = gripper_action and not closing
                    total = max(control_length(value) for value in control_seq.values())
                    begin = 0
                    while begin < total:
                        remaining = sample_stride - sim_step % sample_stride
                        end = min(total, begin + remaining)
                        block = {key: control_slice(value, begin, end) for key, value in control_seq.items()}
                        take_dense_action(block, save_freq=None)
                        sim_step += end - begin
                        begin = end
                        if sim_step % sample_stride == 0:
                            capture_frame()
                            if entry.tool_name in SAMPLED_MOVES:
                                phases.append({
                                    "action": "sample", "state": object_motion_state(env, harness.objects, arm),
                                    "closing": closing, "releasing": releasing,
                                })
                    phases.append({
                        "action": native.action, "state": object_motion_state(env, harness.objects, arm),
                        "closing": closing, "releasing": releasing,
                    })
                    return True

                env.take_dense_action = replay_dense
                ok_move = env.move(act_tuple)
                if not ok_move or not env.plan_success:
                    err = f"Pass 2 move failed at step {entry.step_idx} ({entry.tool_name})."
                    break
                issues = inspect_primitive_quality(
                    entry.tool_name, entry.args, arm, before, phases, harness.objects,
                    preceding_placement(replayed_entries, arm),
                )
                if entry.tool_name == "place_object" and entry.args.get("require_task_success") and not env.check_success():
                    issues.append({"code": "final_placement_did_not_complete_task"})
                quality_failures.extend({"step": entry.step_idx, "tool": entry.tool_name, **issue} for issue in issues)
                replayed_entries.append(entry)
            if frame_sim_steps[-1] != sim_step:
                capture_frame()
        except Exception as exc:
            err = f"Pass 2 exception: {type(exc).__name__}: {exc}"
        finally:
            env.take_dense_action = take_dense_action
            env.save_data = False
            env.need_plan = True

        p_ok = bool(env.plan_success) and (err is None)
        c_ok = bool(env.check_success())
        if c_ok:
            pending = pending_release(replayed_entries, get_scene_state_summary(env, harness.objects))
            if pending:
                quality_failures.append({"code": "placement_release_unverified", **pending})
        consumed_ok = (env.left_cnt == len(all_left)) and (env.right_cnt == len(all_right))
        return h_frames, l_frames, r_frames, j_vecs, err, p_ok, c_ok, consumed_ok

    # Replay from the original rollout in a new scene. This avoids certifying paths
    # that only succeed with a contact history left by exploration.
    (
        head_frames,
        left_frames,
        right_frames,
        joint_vectors,
        replay_error,
        pass2_plan_success,
        pass2_check_success,
        paths_consumed_ok,
    ) = _execute_pass2_once()

    # 4. Build VLAct-aligned observation.state & action tensors
    num_frames = len(joint_vectors)
    if num_frames >= 2:
        vec_arr = np.stack(joint_vectors, axis=0).astype(np.float32)  # (N, 14)
        obs_state = vec_arr.copy()
        actions = np.concatenate([vec_arr[1:], vec_arr[-1:]], axis=0).astype(np.float32)  # action[t] = vec[min(t+1, last)]
    elif num_frames == 1:
        vec_arr = np.stack(joint_vectors, axis=0).astype(np.float32)
        obs_state = vec_arr.copy()
        actions = vec_arr.copy()
    else:
        obs_state = np.zeros((0, 14), dtype=np.float32)
        actions = np.zeros((0, 14), dtype=np.float32)

    # 5. Hard Data Integrity Checks (no NaN, within URDF joint limits, aligned cameras & actions)
    integrity_errors: List[str] = []
    if num_frames < 2:
        integrity_errors.append(f"Too few recorded frames: {num_frames}")
    if not (len(head_frames) == len(left_frames) == len(right_frames) == num_frames):
        integrity_errors.append("Camera frame counts do not match joint_action count.")
    if num_frames > 0:
        if not np.all(np.isfinite(obs_state)) or not np.all(np.isfinite(actions)):
            integrity_errors.append("Non-finite (NaN/Inf) values found in observation.state or action.")
        else:
            arm_lows, arm_highs = _get_robot_arm_joint_limits(env)
            n_left = len(env.robot.left_arm_joints)
            n_right = len(env.robot.right_arm_joints)
            arm_vals = np.concatenate(
                [obs_state[:, :n_left], obs_state[:, n_left + 1 : n_left + 1 + n_right]],
                axis=1,
            )
            tol = 0.08  # small PD drive tolerance (rad)
            below = float(np.min(arm_vals - (arm_lows - tol)))
            above = float(np.max(arm_vals - (arm_highs + tol)))
            if below < 0.0 or above > 0.0:
                integrity_errors.append(f"Arm joint out of URDF limits (min_margin={below:.4f}, max_excess={above:.4f}).")
            grip_vals = np.concatenate([obs_state[:, n_left : n_left + 1], obs_state[:, -1:]], axis=1)
            if float(np.min(grip_vals)) < -0.05 or float(np.max(grip_vals)) > 1.05:
                integrity_errors.append(
                    f"Gripper values out of [0,1] bounds: [{float(np.min(grip_vals)):.3f}, {float(np.max(grip_vals)):.3f}]."
                )
    if not paths_consumed_ok:
        integrity_errors.append(
            f"Cached path mismatch: left {env.left_cnt}/{len(all_left)}, right {env.right_cnt}/{len(all_right)}."
        )

    if frame_sim_steps and (
        frame_sim_steps[0] != 0
        or any(b - a != sample_stride for a, b in zip(frame_sim_steps[:-2], frame_sim_steps[1:-1]))
        or (len(frame_sim_steps) > 1 and not 0 < frame_sim_steps[-1] - frame_sim_steps[-2] <= sample_stride)
    ):
        integrity_errors.append("Non-continuous camera and joint sampling across native actions.")
    integrity_passed = len(integrity_errors) == 0
    quality_passed = pass2_plan_success and not quality_failures
    hard_gate_passed = bool(pass2_plan_success and pass2_check_success and integrity_passed and quality_passed)

    # Save golden rescue_traj.pt ONLY if hard gate passed and path provided
    saved_traj_str: Optional[str] = None
    if hard_gate_passed and save_traj_path is not None:
        save_traj_path = Path(save_traj_path).resolve()
        save_traj_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "task_name": harness.current_task_name,
            "seed": harness.current_seed,
            "t_start": harness.t_start,
            "save_freq": int(save_freq),
            "num_frames": int(num_frames),
            "frame_sim_steps": frame_sim_steps,
            "head_rgb": np.stack(head_frames, axis=0),
            "left_rgb": np.stack(left_frames, axis=0),
            "right_rgb": np.stack(right_frames, axis=0),
            "observation.state": obs_state,
            "action": actions,
            "clean_tool_trace": harness.get_clean_tool_trace(),
            "pass2_plan_success": pass2_plan_success,
            "pass2_check_success": pass2_check_success,
            "trajectory_quality_passed": quality_passed,
            "metadata": metadata or {},
        }
        torch.save(payload, save_traj_path)
        saved_traj_str = str(save_traj_path)

    return {
        "ok": hard_gate_passed,
        "hard_gate_passed": hard_gate_passed,
        "pass2_plan_success": pass2_plan_success,
        "pass2_check_success": pass2_check_success,
        "integrity_passed": integrity_passed,
        "integrity_errors": integrity_errors,
        "trajectory_quality_passed": quality_passed,
        "trajectory_quality_failures": quality_failures,
        "replay_error": replay_error,
        "num_frames": num_frames,
        "frame_sim_steps": frame_sim_steps,
        "clean_steps": len(harness.clean_stack),
        "clean_tool_trace": harness.get_clean_tool_trace(),
        "replay_mode": "fresh_scene",
        "used_fresh_reset_fallback": False,
        "fresh_reset_sec": round(fresh_reset_sec, 3),
        "record_sec": round(time.perf_counter() - t0, 3),
        "saved_traj_path": saved_traj_str,
        "head_frames": head_frames,
    }


def _annotate_banner(
    rgb: np.ndarray,
    border_rgb: Tuple[int, int, int],
    label: str,
    center_banner: Optional[str] = None,
) -> np.ndarray:
    img = np.asarray(rgb, dtype=np.uint8).copy()
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), border_rgb, thickness=5)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(label, font, 0.50, 1)
    cv2.rectangle(img, (6, 6), (6 + tw + 12, 6 + th + baseline + 8), (15, 15, 15), thickness=-1)
    cv2.rectangle(img, (6, 6), (6 + tw + 12, 6 + th + baseline + 8), border_rgb, thickness=1)
    cv2.putText(img, label, (12, 6 + th + 4), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    if center_banner:
        (cw, ch), cb = cv2.getTextSize(center_banner, font, 0.58, 2)
        cx = max(8, (w - cw) // 2)
        cy = h // 2
        cv2.rectangle(img, (cx - 10, cy - ch - 10), (cx + cw + 10, cy + cb + 10), (20, 20, 20), thickness=-1)
        cv2.rectangle(img, (cx - 10, cy - ch - 10), (cx + cw + 10, cy + cb + 10), (235, 50, 50), thickness=2)
        cv2.putText(img, center_banner, (cx, cy), font, 0.58, (255, 70, 70), 2, cv2.LINE_AA)
    return img


def render_rescue_preview_mp4(
    save_path: Path,
    base_video_path: Path,
    t_start: int,
    clean_head_frames: List[np.ndarray],
    pre_window: int = 32,
    fps: int = 15,
    accepted: bool = True,
) -> str:
    """Render clean Pass 2 preview MP4: 32 blue-bordered BASE VLA frames + 0.5s red pause + green CLEAN RUA frames."""
    save_path = Path(save_path).resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Read up to `pre_window` frames ending at `t_start` from Step 1 full_video.mp4
    pre_frames: List[Tuple[int, np.ndarray]] = []
    cap = cv2.VideoCapture(str(base_video_path))
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s_end = min(int(t_start), max(0, n_vid - 1))
    s_beg = max(0, s_end - int(pre_window) + 1)
    for st in range(s_beg, s_end + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, st)
        ok, bgr = cap.read()
        if ok:
            pre_frames.append((st, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()

    # Determine unified frame resolution
    if clean_head_frames:
        th, tw = clean_head_frames[0].shape[:2]
    elif pre_frames:
        th, tw = pre_frames[0][1].shape[:2]
    else:
        th, tw = 240, 320

    def _fit(im: np.ndarray) -> np.ndarray:
        if im.shape[0] != th or im.shape[1] != tw:
            return cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        return im

    out_frames: List[np.ndarray] = []
    for st, fr in pre_frames:
        out_frames.append(_annotate_banner(_fit(fr), (50, 120, 255), f"BASE VLA | step={st}"))

    # 0.5s red takeover pause at t_start
    pause_base = _fit(clean_head_frames[0]) if clean_head_frames else (_fit(pre_frames[-1][1]) if pre_frames else np.zeros((th, tw, 3), dtype=np.uint8))
    pause_img = _annotate_banner(
        pause_base,
        (235, 50, 50),
        f"TAKEOVER | step={t_start}",
        center_banner=f"RUA TAKEOVER @ step={t_start}",
    )
    for _ in range(max(1, int(round(0.5 * fps)))):
        out_frames.append(pause_img)

    n_clean = len(clean_head_frames)
    color = (40, 200, 90) if accepted else (235, 50, 50)
    title = "CLEAN RUA" if accepted else "REJECTED RUA"
    for idx, fr in enumerate(clean_head_frames):
        out_frames.append(_annotate_banner(_fit(fr), color, f"{title} | frame={idx+1}/{n_clean}"))

    with imageio.get_writer(str(save_path), fps=fps, codec="libx264", quality=8, macro_block_size=None) as writer:
        for fr in out_frames:
            writer.append_data(fr)
    return str(save_path)
