"""Clean RoboTwin 2.0 simulator interface: task setup, fast per-step RGB capture, and deterministic silent replay."""

from __future__ import annotations

import importlib
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from .scene_objects import DiscoveredObject, discover_scene_objects


@contextmanager
def RoboTwinContext(sim_root: Path) -> Iterator[Path]:
    """Temporarily add RoboTwin simulator root to sys.path and chdir into it (required for relative asset paths)."""
    sim_root = Path(sim_root).resolve()
    prev_cwd = os.getcwd()
    paths_to_add = [
        str(sim_root),
        str(sim_root / "description" / "utils"),
    ]
    for p in paths_to_add:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(sim_root)
    try:
        yield sim_root
    finally:
        os.chdir(prev_cwd)


def build_task_args(
    sim_root: Path,
    task_name: str,
    task_config: str = "demo_clean",
    enable_depth: bool = False,
    enable_pointcloud: bool = False,
    render_freq: int = 0,
) -> Dict[str, Any]:
    """Construct canonical RoboTwin 2.0 task arguments matching script/eval_policy.py."""
    sim_root = Path(sim_root).resolve()
    with open(sim_root / "task_config" / f"{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args["task_name"] = task_name
    args["task_config"] = task_config
    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["render_freq"] = int(render_freq)

    # Configure requested sensor modalities cleanly
    data_type = dict(args.get("data_type", {}))
    data_type["rgb"] = True
    data_type["qpos"] = True
    data_type["endpose"] = True
    data_type["depth"] = bool(enable_depth)
    data_type["pointcloud"] = bool(enable_pointcloud)
    data_type["mesh_segmentation"] = False
    data_type["actor_segmentation"] = False
    data_type["third_view"] = False
    args["data_type"] = data_type

    with open(sim_root / "task_config" / "_embodiment_config.yml", "r", encoding="utf-8") as f:
        emb_types = yaml.load(f.read(), Loader=yaml.FullLoader)
    with open(sim_root / "task_config" / "_camera_config.yml", "r", encoding="utf-8") as f:
        cam_cfg = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_cam_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = cam_cfg[head_cam_type]["h"]
    args["head_camera_w"] = cam_cfg[head_cam_type]["w"]

    embodiment_type = args["embodiment"]
    if len(embodiment_type) == 1:
        args["left_robot_file"] = emb_types[embodiment_type[0]]["file_path"]
        args["right_robot_file"] = emb_types[embodiment_type[0]]["file_path"]
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = emb_types[embodiment_type[0]]["file_path"]
        args["right_robot_file"] = emb_types[embodiment_type[1]]["file_path"]
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError(f"Unsupported embodiment spec: {embodiment_type}")

    for side in ("left", "right"):
        robot_rel = args[f"{side}_robot_file"]
        robot_cfg_path = (sim_root / robot_rel / "config.yml").resolve()
        with open(robot_cfg_path, "r", encoding="utf-8") as f:
            args[f"{side}_embodiment_config"] = yaml.load(f.read(), Loader=yaml.FullLoader)

    return args


def create_task_env(sim_root: Path, task_name: str):
    """Instantiate a RoboTwin 2.0 task environment class."""
    with RoboTwinContext(sim_root):
        mod = importlib.import_module(f"envs.{task_name}")
        return getattr(mod, task_name)()


def generate_instruction(
    sim_root: Path,
    task_name: str,
    ep_info: Dict[str, Any],
    seed: int,
    instruction_type: str = "seen",
) -> str:
    """Generate a deterministic task instruction matching RoboTwin's official description generator."""
    with RoboTwinContext(sim_root):
        from generate_episode_instructions import generate_episode_descriptions

        episode_info_list = [ep_info["info"]]
        results = generate_episode_descriptions(task_name, episode_info_list, max_descriptions=10)
        candidates = results[0].get(instruction_type) or results[0].get("seen") or []
        if not candidates:
            return f"Complete the {task_name.replace('_', ' ')} task."
        rng = np.random.RandomState(int(seed))
        return str(candidates[int(rng.randint(0, len(candidates)))])


def capture_head_rgb(task_env: Any) -> np.ndarray:
    """Fast single-camera Head RGB capture (pixel-identical to get_obs()['observation']['head_camera']['rgb'])."""
    task_env._update_render()
    cams = task_env.cameras
    head_cam = None
    for cam, name in zip(cams.static_camera_list, cams.static_camera_name):
        if name == "head_camera":
            head_cam = cam
            break
    if head_cam is None:
        obs = task_env.get_obs()
        return np.asarray(obs["observation"]["head_camera"]["rgb"], dtype=np.uint8).copy()
    head_cam.take_picture()
    rgba = head_cam.get_picture("Color")
    return (rgba * 255).clip(0, 255).astype(np.uint8)[:, :, :3].copy()


def capture_3cam_rgb(task_env: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast 3-camera RGB capture (head, left_wrist, right_wrist), pixel-identical to get_obs()."""
    task_env._update_render()
    cams = task_env.cameras
    head_cam = None
    for cam, name in zip(cams.static_camera_list, cams.static_camera_name):
        if name == "head_camera":
            head_cam = cam
            break
    if head_cam is None or not getattr(cams, "collect_wrist_camera", False):
        obs = task_env.get_obs()
        cam_obs = obs["observation"]
        return (
            np.asarray(cam_obs["head_camera"]["rgb"], dtype=np.uint8).copy(),
            np.asarray(cam_obs["left_camera"]["rgb"], dtype=np.uint8).copy(),
            np.asarray(cam_obs["right_camera"]["rgb"], dtype=np.uint8).copy(),
        )
    head_cam.take_picture()
    cams.left_camera.take_picture()
    cams.right_camera.take_picture()
    head = (head_cam.get_picture("Color") * 255).clip(0, 255).astype(np.uint8)[:, :, :3].copy()
    left = (cams.left_camera.get_picture("Color") * 255).clip(0, 255).astype(np.uint8)[:, :, :3].copy()
    right = (cams.right_camera.get_picture("Color") * 255).clip(0, 255).astype(np.uint8)[:, :, :3].copy()
    return head, left, right


def snapshot_env_state(
    task_env: Any, objects: Optional[Dict[str, DiscoveredObject]] = None
) -> Dict[str, Any]:
    """Capture current robot joints and world poses keyed by discovered scene object ID."""
    left_q = list(task_env.robot.get_left_arm_jointState())
    right_q = list(task_env.robot.get_right_arm_jointState())
    qpos = np.asarray(left_q + right_q, dtype=np.float64)

    if objects is None:
        objects = discover_scene_objects(task_env)
    actor_poses: Dict[str, np.ndarray] = {}
    actor_colors: Dict[str, Tuple[float, float, float]] = {}
    for object_id, obj in objects.items():
        pose = obj.wrapper.get_pose()
        actor_poses[object_id] = np.concatenate([pose.p, pose.q]).astype(np.float64)
        if obj.solid_color_rgb is not None:
            actor_colors[object_id] = obj.solid_color_rgb

    return {
        "step": int(task_env.take_action_cnt),
        "qpos": qpos,
        "actor_poses": actor_poses,
        "actor_colors_rgb": actor_colors,
    }


def silent_replay_prefix(
    sim_root: Path,
    task_name: str,
    seed: int,
    executed_actions: Sequence[np.ndarray],
    t_target: int,
    task_config: str = "demo_clean",
    enable_depth_at_target: bool = True,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any], Dict[str, float]]:
    """Deterministically reset to `seed` and silently execute `executed_actions[:t_target]` without rendering.

    Only at `t_target` is rendering + RGB-D observation enabled and captured.
    Returns `(task_env, obs_at_target, state_snapshot, timing_dict)`.
    Caller is responsible for calling `task_env.close_env(clear_cache=True)` when done.
    """
    t0 = time.perf_counter()
    task_args = build_task_args(
        sim_root=sim_root,
        task_name=task_name,
        task_config=task_config,
        enable_depth=False,
        enable_pointcloud=False,
        render_freq=0,
    )
    task_env = create_task_env(sim_root, task_name)
    with RoboTwinContext(sim_root):
        t_setup0 = time.perf_counter()
        task_env.setup_demo(now_ep_num=0, seed=int(seed), is_test=True, **task_args)
        t_setup = time.perf_counter() - t_setup0

        n_replay = min(int(t_target), len(executed_actions))
        t_step0 = time.perf_counter()
        for idx in range(n_replay):
            act = np.asarray(executed_actions[idx], dtype=np.float64)
            task_env.take_action(act, action_type="qpos")
            if task_env.eval_success:
                break
        t_steps = time.perf_counter() - t_step0

        t_obs0 = time.perf_counter()
        task_env.data_type["depth"] = bool(enable_depth_at_target)
        obs = task_env.get_obs()
        state = snapshot_env_state(task_env)
        t_obs = time.perf_counter() - t_obs0

    timings = {
        "setup_sec": float(t_setup),
        "silent_steps_sec": float(t_steps),
        "rgbd_obs_sec": float(t_obs),
        "total_sec": float(time.perf_counter() - t0),
        "replayed_steps": int(task_env.take_action_cnt),
    }
    return task_env, obs, state, timings
