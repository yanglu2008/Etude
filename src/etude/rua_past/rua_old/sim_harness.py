"""Task-agnostic privileged simulator harness for atomic recovery primitives.

Discard failed motion paths and rebuild the clean prefix in a fresh physics scene
when a failed or reverted action has advanced the simulator. Keep native cuRobo
paths for the independent Pass 2 recording.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from etude.sim.robotwin_env import build_task_args, capture_head_rgb, create_task_env
from .scene_introspect import (
    DiscoveredObject,
    _aabb_min_distance,
    _compute_world_obb,
    _extract_contacts_by_identity,
    _tabletop_bounds,
    capture_initial_object_refs,
    compute_geometry,
    discover_scene_objects,
    get_object_details,
    get_scene_state_summary,
    plan_pose_chain,
    resolve_placement_target,
)
from .visual_feedback import MotionObservation, grasp_candidate_image
from .trajectory_tree import TrajectoryTree
from .trajectory_quality import SAMPLED_MOVES, inspect_primitive_quality, object_grasp_scale, object_motion_state, pending_release, preceding_placement


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def control_length(control: Optional[Dict[str, Any]]) -> int:
    if control is None:
        return 0
    return len(control["position"]) if "position" in control else int(control["num_step"])


def control_slice(control: Optional[Dict[str, Any]], begin: int, end: int) -> Optional[Dict[str, Any]]:
    if control is None or begin >= control_length(control):
        return None
    if "position" in control:
        return {**control, "position": control["position"][begin:end], "velocity": control["velocity"][begin:end]}
    result = control["result"][begin:end]
    return {**control, "result": result, "num_step": len(result)}


def grasp_execution_profile(args: dict, default_lift: bool = False) -> tuple:
    return (
        bool(args.get("lift_after_grasp", default_lift)), float(args.get("gripper_pos", 0.0)),
        args.get("lift_distance"), args.get("lift_toward_workspace"), bool(args.get("approach_via_above")),
    )


def _get_physx_system(scene: Any) -> Any:
    if hasattr(scene, "physx_system"):
        return scene.physx_system
    if hasattr(scene, "get_system"):
        return scene.get_system("physx")
    return None


@dataclass
class SimSnapshot:
    physx_bytes: Optional[bytes]
    explicit_state: Dict[str, Any]
    python_sidecar: Dict[str, Any]
    capture_ms: float


@dataclass
class CleanActionEntry:
    step_idx: int
    tool_name: str
    args: Dict[str, Any]
    cached_left_paths: List[Any]
    cached_right_paths: List[Any]
    elapsed_sec: float = 0.0


def _capture_explicit_physx_state(task_env: Any) -> Dict[str, Any]:
    """Explicit per-actor & per-articulation PhysX state backup (fallback if pack/unpack ever drifts)."""
    import sapien.physx as px

    rigid_states: List[Tuple[Any, Any, np.ndarray, np.ndarray, bool]] = []
    for ent in task_env.scene.get_all_actors():
        for comp in ent.get_components():
            if isinstance(comp, px.PhysxRigidDynamicComponent):
                rigid_states.append(
                    (
                        comp,
                        ent.get_pose(),
                        np.array(comp.get_linear_velocity(), dtype=np.float64),
                        np.array(comp.get_angular_velocity(), dtype=np.float64),
                        bool(comp.is_sleeping() if callable(comp.is_sleeping) else comp.is_sleeping),
                    )
                )

    art_states: List[Tuple[Any, Any, np.ndarray, np.ndarray, np.ndarray, List[Tuple[Any, Any, Any]]]] = []
    for art in task_env.scene.get_all_articulations():
        joint_drives = []
        for j in art.get_active_joints():
            dt = j.get_drive_target()
            dvt = j.get_drive_velocity_target()
            joint_drives.append(
                (
                    j,
                    float(dt[0]) if hasattr(dt, "__len__") else float(dt),
                    float(dvt[0]) if hasattr(dvt, "__len__") else float(dvt),
                )
            )
        art_states.append(
            (
                art,
                art.get_root_pose(),
                np.array(art.get_qpos(), dtype=np.float64),
                np.array(art.get_qvel(), dtype=np.float64),
                np.array(art.get_qf(), dtype=np.float64),
                joint_drives,
            )
        )
    return {"rigid_states": rigid_states, "art_states": art_states}


def _restore_explicit_physx_state(explicit_state: Dict[str, Any]) -> None:
    for comp, pose, lin_vel, ang_vel, was_sleeping in explicit_state["rigid_states"]:
        comp.set_pose(pose)
        comp.set_linear_velocity(lin_vel)
        comp.set_angular_velocity(ang_vel)
        if was_sleeping:
            comp.put_to_sleep()
        else:
            comp.wake_up()
    for art, root_pose, qpos, qvel, qf, joint_drives in explicit_state["art_states"]:
        art.set_root_pose(root_pose)
        art.set_qpos(qpos)
        art.set_qvel(qvel)
        art.set_qf(qf)
        for j, dt, dvt in joint_drives:
            j.set_drive_target(dt)
            j.set_drive_velocity_target(dvt)


def capture_snapshot(task_env: Any, include_explicit_fallback: bool = True) -> SimSnapshot:
    """Capture SAPIEN 3 PhysxCpuSystem.pack() + RoboTwin Python sidecar state in milliseconds."""
    t0 = time.perf_counter()
    physx_sys = _get_physx_system(task_env.scene)
    physx_bytes = physx_sys.pack() if (physx_sys is not None and hasattr(physx_sys, "pack")) else None

    # Always capture robot joint drive targets (explicitly restored after unpack for guaranteed PD sync)
    robot_drives: List[Tuple[Any, float, float]] = []
    seen_art: set[int] = set()
    for art_attr in ("left_entity", "right_entity"):
        art = getattr(task_env.robot, art_attr, None)
        if art is not None and id(art) not in seen_art:
            seen_art.add(id(art))
            for j in art.get_active_joints():
                dt = j.get_drive_target()
                dvt = j.get_drive_velocity_target()
                robot_drives.append(
                    (
                        j,
                        float(dt[0]) if hasattr(dt, "__len__") else float(dt),
                        float(dvt[0]) if hasattr(dvt, "__len__") else float(dvt),
                    )
                )

    sidecar = {
        "left_gripper_val": float(task_env.robot.left_gripper_val),
        "right_gripper_val": float(task_env.robot.right_gripper_val),
        "plan_success": bool(task_env.plan_success),
        "FRAME_IDX": int(getattr(task_env, "FRAME_IDX", 0)),
        "take_action_cnt": int(getattr(task_env, "take_action_cnt", 0)),
        "eval_success": bool(getattr(task_env, "eval_success", False)),
        "left_cnt": int(getattr(task_env, "left_cnt", 0)),
        "right_cnt": int(getattr(task_env, "right_cnt", 0)),
        "robot_drives": robot_drives,
    }
    explicit = _capture_explicit_physx_state(task_env) if include_explicit_fallback else {}
    ms = (time.perf_counter() - t0) * 1000.0
    return SimSnapshot(
        physx_bytes=physx_bytes,
        explicit_state=explicit,
        python_sidecar=sidecar,
        capture_ms=ms,
    )


def restore_snapshot(task_env: Any, snap: SimSnapshot, force_explicit: bool = False) -> float:
    """Restore SAPIEN 3 PhysX + RoboTwin Python sidecar state cleanly in milliseconds."""
    t0 = time.perf_counter()
    physx_sys = _get_physx_system(task_env.scene)
    if (not force_explicit) and (snap.physx_bytes is not None) and (physx_sys is not None) and hasattr(physx_sys, "unpack"):
        physx_sys.unpack(snap.physx_bytes)
    elif snap.explicit_state:
        _restore_explicit_physx_state(snap.explicit_state)
    else:
        raise RuntimeError("No valid snapshot payload available to restore.")

    sc = snap.python_sidecar
    for j, dt, dvt in sc["robot_drives"]:
        j.set_drive_target(dt)
        j.set_drive_velocity_target(dvt)

    task_env.robot.left_gripper_val = sc["left_gripper_val"]
    task_env.robot.right_gripper_val = sc["right_gripper_val"]
    task_env.plan_success = sc["plan_success"]
    task_env.FRAME_IDX = sc["FRAME_IDX"]
    task_env.take_action_cnt = sc["take_action_cnt"]
    task_env.eval_success = sc["eval_success"]
    task_env.left_cnt = sc["left_cnt"]
    task_env.right_cnt = sc["right_cnt"]
    task_env._update_render()
    return (time.perf_counter() - t0) * 1000.0


def build_primitive_action(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    tool_name: str,
    args: Dict[str, Any],
) -> Tuple[Any, Optional[str]]:
    """Translate a generic tool call into RoboTwin's native `(ArmTag, list[Action])` tuple."""
    from envs.utils import ArmTag

    arm_str = str(args.get("arm", "")).lower()
    if arm_str not in ("left", "right"):
        return None, f"Invalid arm '{arm_str}'. Must be 'left' or 'right'."
    arm = ArmTag(arm_str)

    if tool_name == "grasp_object":
        oid = str(args["object_id"])
        if oid not in objects:
            return None, f"Unknown object_id '{oid}'. Valid: {sorted(objects.keys())}"
        pre_grasp_dis = float(args.get("pre_grasp_dis", 0.06))
        grasp_dis = float(args.get("grasp_dis", 0.0))
        gripper_pos = float(args.get("gripper_pos", 0.0))
        pre_grasp_pose = args.get("pre_grasp_pose_xyz_wxyz")
        grasp_pose = args.get("grasp_pose_xyz_wxyz")
        if pre_grasp_pose is not None or grasp_pose is not None:
            if not all(
                isinstance(pose, list) and len(pose) == 7 and np.isfinite(np.asarray(pose, dtype=float)).all()
                for pose in (pre_grasp_pose, grasp_pose)
            ):
                return None, "An explicit grasp requires both finite 7-D world poses from the geometry candidate."
            actions = [
                *task_env.open_gripper(arm_tag=arm, pos=1.0)[1],
                *task_env.move_to_pose(arm_tag=arm, target_pose=[float(v) for v in pre_grasp_pose])[1],
                *task_env.move_to_pose(arm_tag=arm, target_pose=[float(v) for v in grasp_pose])[1],
                *task_env.close_gripper(arm_tag=arm, pos=gripper_pos)[1],
            ]
        else:
            cp_id = args.get("contact_point_id")
            if cp_id is not None:
                cp_id = [int(x) for x in cp_id] if isinstance(cp_id, list) else int(cp_id)
            arm, actions = task_env.grasp_actor(
                objects[oid].wrapper,
                arm_tag=arm,
                pre_grasp_dis=pre_grasp_dis,
                grasp_dis=grasp_dis,
                gripper_pos=gripper_pos,
                contact_point_id=cp_id,
            )
        if actions and args.get("approach_via_above"):
            width = object_grasp_scale(objects[oid])
            if width is None:
                return None, "A raised approach requires valid object extents."
            first_move = next(i for i, action in enumerate(actions) if action.action == "move")
            above = list(actions[first_move].target_pose)
            above[2] += width
            actions[first_move:first_move] = task_env.move_to_pose(arm_tag=arm, target_pose=above)[1]
        if actions and args.get("lift_after_grasp"):
            width = object_grasp_scale(objects[oid])
            if width is None:
                return None, "A verified pickup requires valid object extents."
            pose = list(next(action.target_pose for action in reversed(actions) if action.action == "move"))
            pose[2] += float(args.get("lift_distance", width * 1.25))
            actions.extend(task_env.move_to_pose(arm_tag=arm, target_pose=pose)[1])
        return (arm, actions), None

    if tool_name == "place_object":
        oid = str(args["object_id"])
        if oid not in objects:
            return None, f"Unknown object_id '{oid}'. Valid: {sorted(objects.keys())}"
        if args.get("support_surface") == "table":
            bounds = _tabletop_bounds(task_env)
            xy = np.asarray(args.get("target_xy"), dtype=float)
            if not bounds or xy.shape != (2,) or not np.isfinite(xy).all():
                return None, "A supported tabletop placement requires finite target_xy and observed table geometry."
            if (xy <= bounds["min_xy"]).any() or (xy >= bounds["max_xy"]).any():
                return None, "The requested target lies outside the observed tabletop."
            origin = np.asarray(objects[oid].wrapper.get_pose().p, dtype=float)
            hover = np.asarray(getattr(task_env.robot, f"get_{arm_str}_ee_pose")(), dtype=float)
            hover_origin = origin.copy()
            hover_origin[:2] = xy
            if args.get("align_to_table"):
                box = _compute_world_obb(objects[oid])
                if box is None:
                    return None, "Table alignment requires valid object extents."
                extent = np.linalg.norm(box["half_extents"]) + np.linalg.norm(box["center_world"] - origin)
                hover_origin[2] = max(origin[2], bounds["surface_z"] + extent)
                if task_env.need_plan:
                    hover = np.asarray(task_env.get_place_pose(
                        objects[oid].wrapper, arm_tag=arm, target_pose=hover_origin.tolist() + [1, 0, 0, 0],
                        constrain="free", pre_dis=0.0, pre_dis_axis="fp",
                    ))
            else:
                hover[:2] += xy - origin[:2]
            lower = hover.copy()
            lower[2] -= max(0.0, hover_origin[2] - bounds["surface_z"])
            actions = [
                *task_env.move_to_pose(arm_tag=arm, target_pose=hover.tolist())[1],
                *task_env.move_to_pose(arm_tag=arm, target_pose=lower.tolist())[1],
                *task_env.open_gripper(arm_tag=arm, pos=1.0)[1],
            ]
            return (arm, actions), None
        try:
            target_pose = resolve_placement_target(objects, args)
        except (TypeError, ValueError) as exc:
            return None, str(exc)
        fp_id = args.get("functional_point_id", None)
        if fp_id is not None:
            fp_id = int(fp_id)
        constrain = str(args.get("constrain", "auto"))
        pre_dis = float(args.get("pre_dis", 0.06))
        dis = float(args.get("dis", 0.0))
        pre_dis_axis = args.get("pre_dis_axis", "fp" if fp_id is not None else "grasp")
        is_open = bool(args.get("is_open", True))
        act_tuple = task_env.place_actor(
            objects[oid].wrapper,
            arm_tag=arm,
            target_pose=target_pose,
            functional_point_id=fp_id,
            constrain=constrain,
            pre_dis=pre_dis,
            dis=dis,
            pre_dis_axis=pre_dis_axis,
            is_open=is_open,
        )
        return act_tuple, None

    if tool_name == "move_by_displacement":
        dx = float(args.get("dx", 0.0))
        dy = float(args.get("dy", 0.0))
        dz = float(args.get("dz", 0.0))
        quat = args.get("quat", None)
        if quat is not None:
            quat = [float(v) for v in quat]
            if len(quat) != 4:
                return None, f"quat must have 4 elements [qw,qx,qy,qz], got {len(quat)}"
        move_axis = str(args.get("move_axis", "world"))
        act_tuple = task_env.move_by_displacement(
            arm_tag=arm,
            x=dx,
            y=dy,
            z=dz,
            quat=quat,
            move_axis=move_axis,
        )
        return act_tuple, None

    if tool_name == "move_to_pose":
        target_pose = [float(v) for v in args["target_pose"]]
        if len(target_pose) != 7:
            return None, f"target_pose must have 7 elements [x,y,z,qw,qx,qy,qz], got {len(target_pose)}"
        act_tuple = task_env.move_to_pose(arm_tag=arm, target_pose=target_pose)
        return act_tuple, None

    if tool_name == "set_gripper":
        target_pos = float(args.get("target_pos", 1.0))
        target_pos = float(np.clip(target_pos, 0.0, 1.0))
        if target_pos >= 0.5:
            act_tuple = task_env.open_gripper(arm_tag=arm, pos=target_pos)
        else:
            act_tuple = task_env.close_gripper(arm_tag=arm, pos=target_pos)
        return act_tuple, None

    if tool_name == "back_to_origin":
        act_tuple = task_env.back_to_origin(arm_tag=arm)
        return act_tuple, None

    return None, f"Unsupported primitive tool '{tool_name}'."


@contextmanager
def _observe_plan_path(robot: Any, arm: str, failures: List[Dict[str, Any]]):
    """Capture RoboTwin's failed move and cuRobo status when the local planner exposes it."""
    method = f"{arm}_plan_path"
    original = getattr(robot, method, None)
    if original is None:
        yield
        return
    planner = getattr(robot, f"{arm}_planner", None)
    motion_gen = getattr(planner, "motion_gen", None)
    plan_single = getattr(motion_gen, "plan_single", None)
    solver_status = None

    def observe_solver(*args: Any, **kwargs: Any):
        nonlocal solver_status
        result = plan_single(*args, **kwargs)
        status = getattr(result, "status", None)
        solver_status = getattr(status, "name", None) or (str(status) if status is not None else None)
        return result

    move_index = 0

    def observe_plan(target_pose: Any, *args: Any, **kwargs: Any):
        nonlocal solver_status, move_index
        solver_status = None
        move_index += 1
        result = original(target_pose, *args, **kwargs)
        status = result.get("status") if isinstance(result, dict) else None
        if status != "Success":
            xyz = target_pose.p if hasattr(target_pose, "p") else target_pose[:3]
            failure = {"move_index": move_index, "target_xyz": [round(float(v), 4) for v in xyz]}
            if status is not None:
                failure["planner_status"] = str(status)
            if solver_status is not None:
                failure["solver_status"] = solver_status
            base = getattr(planner, "robot_origion_pose", None)
            if base is not None:
                failure["base_horizontal_distance_m"] = round(float(np.linalg.norm(np.asarray(xyz)[:2] - base.p[:2])), 4)
            failures.append(failure)
        return result

    try:
        setattr(robot, method, observe_plan)
        if plan_single is not None:
            motion_gen.plan_single = observe_solver
        yield
    finally:
        setattr(robot, method, original)
        if plan_single is not None:
            motion_gen.plan_single = plan_single


_CUROBO_CACHE_PATCHED = False


def _ensure_curobo_obb_cache(obb_slots: int = 16) -> None:
    """Ensure CuroboPlanner allocates dynamic OBB obstacle slots without editing third-party RoboTwin code."""
    global _CUROBO_CACHE_PATCHED
    if _CUROBO_CACHE_PATCHED:
        return
    try:
        from curobo.wrap.reacher.motion_gen import MotionGenConfig

        orig_load = MotionGenConfig.load_from_robot_config

        def _wrapped_load(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("collision_cache") is None:
                kwargs["collision_cache"] = {"obb": int(obb_slots)}
            return orig_load(*args, **kwargs)

        MotionGenConfig.load_from_robot_config = staticmethod(_wrapped_load)
        _CUROBO_CACHE_PATCHED = True
    except Exception:
        pass


class PrivilegedSimHarness:
    """Task-agnostic stateful simulator controller with atomic rollback & pruned action stack."""

    def __init__(self, sim_root: Path, task_config: str = "demo_clean") -> None:
        _ensure_curobo_obb_cache(obb_slots=16)
        self.sim_root = Path(sim_root).resolve()
        self.task_config = str(task_config)
        self.task_env: Any = None
        self.current_task_name: Optional[str] = None
        self.current_seed: Optional[int] = None
        self.t_start: int = 0
        self.last_executed_actions: List[List[float]] = []
        self.objects: Dict[str, DiscoveredObject] = {}
        self.init_refs: Dict[str, Dict[str, Any]] = {}
        self.checkpoints: List[SimSnapshot] = []
        self.clean_stack: List[CleanActionEntry] = []
        self.tree: Optional[TrajectoryTree] = None
        self.video_feedback = False
        self.grasp_candidates: Dict[str, Dict[str, Any]] = {}
        self.grasp_candidate_ids: Dict[tuple, str] = {}
        self.rejected_grasp_candidates: Dict[tuple, List[Dict[str, Any]]] = {}
        self.grasp_candidate_counter = 0
        self.use_explicit_fallback: bool = False
        self.snapshot_smoke_metrics: Optional[Dict[str, Any]] = None

    def _ensure_env(self, task_name: str, seed: int) -> float:
        t0 = time.perf_counter()
        task_args = build_task_args(
            sim_root=self.sim_root,
            task_name=task_name,
            task_config=self.task_config,
            enable_depth=False,
            enable_pointcloud=False,
            render_freq=0,
        )
        if self.task_env is None or self.current_task_name != task_name:
            if self.task_env is not None:
                try:
                    self.task_env.close_env(clear_cache=True)
                except Exception:
                    pass
            self.task_env = create_task_env(self.sim_root, task_name)
            self.current_task_name = task_name
        else:
            # Reuse existing task_env instance so CuroboPlanner stays hot on GPU 0!
            try:
                self.task_env.close_env(clear_cache=False)
            except Exception:
                pass

        self.task_env.setup_demo(now_ep_num=0, seed=int(seed), is_test=True, **task_args)
        self.current_seed = int(seed)
        return time.perf_counter() - t0

    def reset_to_episode(
        self,
        task_name: str,
        seed: int,
        executed_actions: Sequence[Sequence[float]],
        t_start: int,
        trajectory_tree_path: Optional[str] = None,
        source_rollout: Optional[str] = None,
        video_feedback: bool = False,
    ) -> Dict[str, Any]:
        """Reset env to `seed`, silently replay `executed_actions[:t_start]`, and snapshot `S_0`."""
        t0 = time.perf_counter()
        setup_sec = self._ensure_env(task_name=task_name, seed=seed)

        # Discover task objects at step=0 and save initial vertical reference axes
        self.objects = discover_scene_objects(self.task_env)
        self.init_refs = capture_initial_object_refs(self.objects)

        t_rep0 = time.perf_counter()
        n_replay = min(max(0, int(t_start)), len(executed_actions))
        for idx in range(n_replay):
            act = np.asarray(executed_actions[idx], dtype=np.float64)
            self.task_env.take_action(act, action_type="qpos")
            if self.task_env.eval_success:
                break
        replay_sec = time.perf_counter() - t_rep0
        self.t_start = int(n_replay)
        self.last_executed_actions = [list(map(float, a)) for a in executed_actions[:n_replay]]

        # Prepare clean planning state for Pass 1 exploration
        self.task_env.need_plan = True
        self.task_env.save_data = False
        self.task_env.plan_success = True
        self.task_env.eval_success = False
        self.task_env.left_joint_path = []
        self.task_env.right_joint_path = []
        self.task_env.left_cnt = 0
        self.task_env.right_cnt = 0

        s0 = capture_snapshot(self.task_env, include_explicit_fallback=True)
        self.checkpoints = [s0]
        self.clean_stack = []
        self.tree = None
        self.video_feedback = video_feedback
        if trajectory_tree_path:
            self.tree = TrajectoryTree(Path(trajectory_tree_path), {
                "task_name": task_name, "seed": seed, "t_start": self.t_start, "rollout": source_rollout,
            })
        self._clear_grasp_candidates()
        self.grasp_candidate_counter = 0

        state = self.get_scene_state(include_image=True)
        return {
            "ok": True,
            "task_name": task_name,
            "seed": int(seed),
            "t_start": self.t_start,
            "setup_sec": round(setup_sec, 3),
            "replay_sec": round(replay_sec, 3),
            "total_reset_sec": round(time.perf_counter() - t0, 3),
            "s0_capture_ms": round(s0.capture_ms, 3),
            "stack_depth": 0,
            **state,
        }

    def run_snapshot_smoke_test(self) -> Dict[str, Any]:
        """Measure PhysxCpuSystem.pack/unpack latency & restoration accuracy; auto-enable fallback if needed."""
        if self.task_env is None:
            return {"error": "No active episode loaded."}
        s_before = capture_snapshot(self.task_env, include_explicit_fallback=True)
        q_before = np.asarray(
            self.task_env.robot.get_left_arm_real_jointState() + self.task_env.robot.get_right_arm_real_jointState(),
            dtype=np.float64,
        )
        d_before = np.asarray(
            self.task_env.robot.get_left_arm_jointState() + self.task_env.robot.get_right_arm_jointState(),
            dtype=np.float64,
        )
        poses_before = {
            oid: np.concatenate([obj.wrapper.get_pose().p, obj.wrapper.get_pose().q])
            for oid, obj in self.objects.items()
        }

        # Perturb simulator with a small safe displacement + gripper step
        self.task_env.plan_success = True
        self.task_env.need_plan = True
        self.task_env.save_data = False
        moved = self.task_env.move(self.task_env.move_by_displacement(arm_tag=self._arm_tag("right"), z=0.04))
        if not moved:
            self.task_env.plan_success = True
            moved = self.task_env.move(self.task_env.open_gripper(arm_tag=self._arm_tag("right"), pos=0.5))

        q_perturbed = np.asarray(
            self.task_env.robot.get_left_arm_real_jointState() + self.task_env.robot.get_right_arm_real_jointState(),
            dtype=np.float64,
        )
        perturb_delta = float(np.max(np.abs(q_perturbed - q_before)))

        # Test native PhysxCpuSystem.pack/unpack restore
        unpack_ms = restore_snapshot(self.task_env, s_before, force_explicit=False)
        q_after = np.asarray(
            self.task_env.robot.get_left_arm_real_jointState() + self.task_env.robot.get_right_arm_real_jointState(),
            dtype=np.float64,
        )
        d_after = np.asarray(
            self.task_env.robot.get_left_arm_jointState() + self.task_env.robot.get_right_arm_jointState(),
            dtype=np.float64,
        )
        max_q_err = float(np.max(np.abs(q_after - q_before)))
        max_drive_err = float(np.max(np.abs(d_after - d_before)))
        max_obj_err = max(
            (
                float(
                    np.max(
                        np.abs(
                            np.concatenate([obj.wrapper.get_pose().p, obj.wrapper.get_pose().q]) - poses_before[oid]
                        )
                    )
                )
                for oid, obj in self.objects.items()
            ),
            default=0.0,
        )

        # Step 10 physics steps from restored state vs check stability
        mode_used = "physx_pack_unpack"
        if max(max_q_err, max_drive_err, max_obj_err) > 1e-5:
            self.use_explicit_fallback = True
            mode_used = "explicit_fallback"
            unpack_ms = restore_snapshot(self.task_env, s_before, force_explicit=True)
            q_after = np.asarray(
                self.task_env.robot.get_left_arm_real_jointState() + self.task_env.robot.get_right_arm_real_jointState(),
                dtype=np.float64,
            )
            max_q_err = float(np.max(np.abs(q_after - q_before)))

        # Clean up any temporary joint paths appended during smoke perturbation
        self.task_env.left_joint_path = []
        self.task_env.right_joint_path = []
        self.task_env.left_cnt = 0
        self.task_env.right_cnt = 0
        self.task_env.plan_success = True

        self.snapshot_smoke_metrics = {
            "mode_used": mode_used,
            "physx_bytes_len": len(s_before.physx_bytes) if s_before.physx_bytes is not None else 0,
            "pack_ms": round(s_before.capture_ms, 3),
            "unpack_ms": round(unpack_ms, 3),
            "perturb_delta_q": round(perturb_delta, 5),
            "max_qpos_err": max_q_err,
            "max_drive_target_err": max_drive_err,
            "max_object_pose_err": max_obj_err,
            "passed": max(max_q_err, max_drive_err, max_obj_err) <= 1e-5,
        }
        return self.snapshot_smoke_metrics

    @staticmethod
    def _arm_tag(arm_str: str) -> Any:
        from envs.utils import ArmTag

        return ArmTag(arm_str)

    def get_scene_state(self, include_image: bool = True) -> Dict[str, Any]:
        if self.task_env is None:
            return {"error": "No active episode loaded."}
        summary = get_scene_state_summary(self.task_env, self.objects, self.init_refs)
        if summary["check_success"]:
            release = pending_release(self.clean_stack, summary)
            if release:
                summary["pending_release"] = release
                summary["check_success"] = False
        out: Dict[str, Any] = {
            "stack_depth": len(self.clean_stack),
            "scene_state": summary,
        }
        if self.tree is not None:
            out["active_node"] = self.tree.active
            out["active_lineage"] = self.tree.lineage(self.tree.active)
            out["trajectory_ticks"] = sum(self.tree.node(node).get("native_ticks", 0) for node in out["active_lineage"])
        if include_image:
            rgb = capture_head_rgb(self.task_env)
            out["head_rgb_b64"] = _encode_jpeg_b64(rgb)
        return out

    def get_object_details(self, object_id: str) -> Dict[str, Any]:
        if self.task_env is None:
            return {"error": "No active episode loaded."}
        details = get_object_details(self.task_env, self.objects, object_id)
        if details.get("contact_points"):
            picture = grasp_candidate_image(
                self.task_env, details["pose_xyz_wxyz"][:3], details["contact_points"], obb=False,
            )
            if picture:
                details["visual_feedback_b64"] = picture
        return details

    def fresh_reset_to_t_start(self) -> float:
        """Create a brand-new PhysX scene via `setup_demo(seed) + silent_replay(t_start)` (zero rollback cache)."""
        if self.current_task_name is None or self.current_seed is None:
            raise RuntimeError("No active episode loaded for fresh reset.")
        t0 = time.perf_counter()
        self._ensure_env(task_name=self.current_task_name, seed=self.current_seed)
        self.objects = discover_scene_objects(self.task_env)
        self.init_refs = capture_initial_object_refs(self.objects)
        for idx in range(min(self.t_start, len(self.last_executed_actions))):
            act = np.asarray(self.last_executed_actions[idx], dtype=np.float64)
            self.task_env.take_action(act, action_type="qpos")
            if self.task_env.eval_success:
                break
        self.task_env.plan_success = True
        self.task_env.eval_success = False
        return time.perf_counter() - t0

    def _restore_clean_prefix(self, depth: int) -> float:
        """Rebuild the branch from native cached paths in a fresh contact scene."""
        return self._restore_clean_entries(self.clean_stack[:depth])

    def _restore_clean_entries(self, prefix: List[CleanActionEntry]) -> float:
        started = time.perf_counter()
        self.fresh_reset_to_t_start()
        env = self.task_env
        env.need_plan = False
        env.save_data = False
        env.left_joint_path = [deepcopy(path) for entry in prefix for path in entry.cached_left_paths]
        env.right_joint_path = [deepcopy(path) for entry in prefix for path in entry.cached_right_paths]
        env.left_cnt = env.right_cnt = 0
        root_snapshot = capture_snapshot(env)
        try:
            for entry in prefix:
                action, error = build_primitive_action(env, self.objects, entry.tool_name, entry.args)
                if error or action is None or not env.move(action) or not env.plan_success:
                    raise RuntimeError(f"Cannot reconstruct clean checkpoint {entry.step_idx}: {error or entry.tool_name}")
            if env.left_cnt != len(env.left_joint_path) or env.right_cnt != len(env.right_joint_path):
                raise RuntimeError("Clean checkpoint did not consume all cached planner paths")
        finally:
            env.need_plan = True
        self.clean_stack = prefix
        self.checkpoints = [root_snapshot]
        return (time.perf_counter() - started) * 1000.0

    def _clear_grasp_candidates(self) -> None:
        self.grasp_candidates.clear()
        self.grasp_candidate_ids.clear()
        self.rejected_grasp_candidates.clear()

    def preview_table_handoff(self, object_id: str, arm: str, align_to_table: bool) -> dict:
        """Suggest clear tabletop set-downs that the holding arm can reach."""
        env = self.task_env
        if env is None or object_id not in self.objects or arm not in ("left", "right"):
            return {"error": "Specify an active object and its holding arm."}
        contacts, _ = _extract_contacts_by_identity(env, self.objects)
        if not contacts[object_id][f"{arm}_gripper"]:
            return {"error": "The specified arm is not in contact with the object."}
        table = _tabletop_bounds(env)
        box = _compute_world_obb(self.objects[object_id])
        if not table or not box:
            return {"error": "Handoff preview requires observed table and object geometry."}
        bases = [
            np.asarray(getattr(env.robot, f"{side}_planner").robot_origion_pose.p[:2])
            for side in ("left", "right")
        ]
        midline = np.mean(bases, axis=0)
        origin_xy = np.asarray(self.objects[object_id].wrapper.get_pose().p[:2])
        radius = float(np.linalg.norm(box["half_extents"])) + float(np.linalg.norm(box["center_world"][:2] - origin_xy))
        lo, hi = np.asarray(table["min_xy"]) + radius, np.asarray(table["max_xy"]) - radius
        if np.any(lo >= hi):
            return {"error": "The object's clearance footprint exceeds the observed tabletop."}
        fixtures = [_compute_world_obb(obj) for oid, obj in self.objects.items() if oid != object_id]
        obstacles = [(fixture["aabb_min"][:2], fixture["aabb_max"][:2]) for fixture in fixtures if fixture is not None]
        xs = np.unique(np.linspace(np.clip(midline[0], lo[0], hi[0]), np.clip(origin_xy[0], lo[0], hi[0]), 3))
        ys = np.linspace(lo[1], (lo[1] + hi[1]) / 2, 4)
        points = []
        for x in xs:
            for y in ys:
                point = np.array([x, y])
                if all(_aabb_min_distance(point, point, low, high) >= radius for low, high in obstacles):
                    points.append(point)
        points.sort(key=lambda point: max(np.linalg.norm(point - base) for base in bases))
        options = []
        self._sync_curobo_obstacles(arm, {object_id}, table_only=False)
        try:
            for point in points:
                args = {
                    "object_id": object_id, "arm": arm, "support_surface": "table",
                    "align_to_table": align_to_table, "target_xy": point.tolist(),
                }
                action, error = build_primitive_action(env, self.objects, "place_object", args)
                if error or action is None:
                    continue
                plans = plan_pose_chain(env.robot, arm, [sub.target_pose for sub in action[1] if sub.action == "move"])
                if len(plans) == 2 and plans[-1].get("status") == "Success":
                    options.append({
                        "place_object_args": args,
                        "base_distance_m": {
                            side: round(float(np.linalg.norm(point - base)), 4) for side, base in zip(("left", "right"), bases)
                        },
                    })
                    if len(options) == 3:
                        break
        finally:
            self._sync_curobo_obstacles(arm, set(), table_only=True)
        return {"object_id": object_id, "arm": arm, "table_handoff_candidates": options}

    def compute_geometry(self, op: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run read-only geometry and IK in the same planner world as tool execution."""
        if op == "preview_table_handoff":
            return self.preview_table_handoff(params.get("object_id"), params.get("arm"), bool(params.get("align_to_table")))
        if op == "propose_obb_grasps" and params.get("arm") == "both":
            sides = [self.compute_geometry(op, {**params, "arm": arm, "_skip_visual": True}) for arm in ("left", "right")]
            candidates = [
                candidate
                for pair in zip_longest(*(side.get("candidates", []) for side in sides))
                for candidate in pair if candidate is not None
            ]
            compatible = [candidate for candidate in candidates if candidate.get("estimated_placement_reachable")]
            candidates = compatible or candidates
            candidates = candidates[:int(params.get("max_candidates", 6))]
            result = {
                "object_id": params.get("object_id"), "arm": "both", "num_feasible": len(candidates),
                "num_estimated_placement_reachable": len(compatible) if params.get("placement_goal") else None,
                "candidates": candidates,
                "arm_diagnostics": {
                    arm: {key: side[key] for key in ("num_feasible", "error") if key in side}
                    for arm, side in zip(("left", "right"), sides)
                },
            }
            if candidates:
                center = _compute_world_obb(self.objects[params["object_id"]])["center_world"]
                picture = grasp_candidate_image(self.task_env, center, candidates, obb=True)
                if picture:
                    result["visual_feedback_b64"] = picture
            return result
        if op == "propose_obb_grasps":
            profile = grasp_execution_profile(params, default_lift=True)
            excluded = {
                identity[2:] for identity, token in self.grasp_candidate_ids.items()
                if identity[:2] == (params.get("object_id"), params.get("arm"))
                and (token, *profile) in self.rejected_grasp_candidates
            }
            params = {**params, "_excluded_approaches": excluded}
        if self.task_env is not None and op == "align_ee_for_object_target":
            try:
                params = {
                    **params, "object_id": params.get("object_id") or params.get("held_object_id"),
                    "target_pose": resolve_placement_target(self.objects, params),
                }
            except (TypeError, ValueError) as exc:
                return {"error": str(exc)}
        synced_arm: Optional[str] = None
        if self.task_env is not None and op in (
            "propose_obb_grasps",
            "align_ee_for_object_target",
            "preview_grasp_candidates",
        ):
            arm_str = str((params or {}).get("arm", "")).lower()
            if arm_str in ("left", "right"):
                tool_proxy = "place_object" if op == "align_ee_for_object_target" else "grasp_object"
                exempt = self._compute_exempt_oids_for_tool(tool_proxy, params or {})
                goal = params.get("placement_goal") if op == "propose_obb_grasps" else None
                if goal and goal.get("target_object_id") in self.objects:
                    exempt.add(goal["target_object_id"])
                self._sync_curobo_obstacles(arm_str, exempt, table_only=False)
                synced_arm = arm_str
        try:
            res = compute_geometry(op=op, params=params, task_env=self.task_env, objects=self.objects)
            # Symmetric coarse-AABB fallback for read-only IK checks when a close-contact fixture blocks everything
            if (
                synced_arm is not None
                and isinstance(res, dict)
                and "error" not in res
                and (
                    (op == "propose_obb_grasps" and int(res.get("num_feasible", 0)) == 0)
                    or (op == "align_ee_for_object_target" and not bool(res.get("reachable", False)))
                )
            ):
                self._sync_curobo_obstacles(synced_arm, set(), table_only=True)
                res_fb = compute_geometry(op=op, params=params, task_env=self.task_env, objects=self.objects)
                if isinstance(res_fb, dict):
                    res_fb["obstacle_fallback_checked"] = True
                    res = res_fb
            if op == "propose_obb_grasps" and res.get("candidates"):
                object_id, arm = res["object_id"], res["arm"]
                for candidate in res["candidates"]:
                    poses = {key: candidate[key] for key in ("pre_grasp_pose_xyz_wxyz", "grasp_pose_xyz_wxyz")}
                    identity = (object_id, arm, *(tuple(values) for values in poses.values()))
                    token = self.grasp_candidate_ids.get(identity)
                    if token is None:
                        self.grasp_candidate_counter += 1
                        token = str(self.grasp_candidate_counter)
                        self.grasp_candidate_ids[identity] = token
                        self.grasp_candidates[token] = {"object_id": object_id, "arm": arm, **poses}
                    candidate["grasp_candidate_id"] = int(token)
                    candidate["arm"] = arm
                    candidate["failed_pickup_here"] = (token, *profile) in self.rejected_grasp_candidates
                if not params.get("_skip_visual"):
                    picture = grasp_candidate_image(
                        self.task_env, res["obb_center_world"], res["candidates"], obb=True,
                    )
                    if picture:
                        res["visual_feedback_b64"] = picture
            return res
        finally:
            if synced_arm is not None:
                self._sync_curobo_obstacles(synced_arm, set(), table_only=True)

    @staticmethod
    def _world_to_curobo_pose(planner: Any, arm_str: str, pos_world: np.ndarray) -> List[float]:
        """Transform a world-frame cuboid center (identity orientation) into CuroboPlanner's base_link frame."""
        import transforms3d as t3d

        world_base = np.concatenate(
            [np.asarray(planner.robot_origion_pose.p, dtype=np.float64), np.asarray(planner.robot_origion_pose.q, dtype=np.float64)]
        )
        world_obj = np.concatenate([np.asarray(pos_world, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0])])
        p_b, q_b = planner._trans_from_world_to_base(world_base, world_obj)
        if "aloha-agilex" not in str(getattr(planner, "yml_path", "")):
            p_c = p_b + np.asarray(planner.frame_bias, dtype=np.float64)
            q_c = q_b
        else:
            T_target = t3d.affines.compose(p_b, t3d.quaternions.quat2mat(q_b), [1, 1, 1])
            T_bias = t3d.affines.compose(planner.frame_bias, np.eye(3), [1, 1, 1])
            rot_ang = -0.02 if arm_str == "left" else -0.01
            T_rot = t3d.affines.compose([0, 0, 0], t3d.axangles.axangle2mat([0, 0, 1], rot_ang), [1, 1, 1])
            T_new = T_rot @ T_bias @ T_target
            p_c = T_new[:3, 3]
            q_c = t3d.quaternions.mat2quat(T_new[:3, :3])
        return [float(v) for v in p_c] + [float(v) for v in q_c]

    def _sync_curobo_obstacles(
        self,
        arm_str: str,
        exempt_oids: set[str],
        table_only: bool = False,
    ) -> List[str]:
        """Inject stationary non-exempt scene objects as generic cuRobo cuboids (100% task-agnostic)."""
        if self.task_env is None:
            return []
        planner = (
            getattr(self.task_env.robot, "left_planner", None)
            if arm_str == "left"
            else getattr(self.task_env.robot, "right_planner", None)
        )
        if planner is None or not hasattr(planner, "motion_gen"):
            return []
        try:
            from curobo.geom.types import WorldConfig
        except Exception:
            return []

        cuboids: Dict[str, Any] = {
            "table": {
                "dims": [0.7, 2.0, 0.04],
                "pose": [
                    float(planner.robot_origion_pose.p[1]),
                    0.0,
                    float(0.74 - planner.robot_origion_pose.p[2]),
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            }
        }
        injected: List[str] = []
        if not table_only:
            # Determine moving arm's current EE/TCP position to avoid start-state collision lockups
            ee_pose = (
                self.task_env.robot.get_left_ee_pose()
                if arm_str == "left"
                else self.task_env.robot.get_right_ee_pose()
            )
            tcp_pose = (
                self.task_env.robot.get_left_tcp_pose()
                if arm_str == "left"
                else self.task_env.robot.get_right_tcp_pose()
            )
            ee_p = np.asarray(ee_pose[:3], dtype=np.float64)
            tcp_p = np.asarray(tcp_pose[:3], dtype=np.float64)

            for oid, obj in self.objects.items():
                if oid in exempt_oids:
                    continue
                obb = _compute_world_obb(obj)
                if obb is None:
                    continue
                bmin, bmax = obb["aabb_min"], obb["aabb_max"]
                dims = np.maximum(bmax - bmin - 0.008, 0.015)  # slight 4mm inset prevents surface grazing false hits
                # Exempt if current arm EE/TCP is already within 7cm of this obstacle (start-state safety)
                d_ee = _aabb_min_distance(ee_p, ee_p, bmin, bmax)
                d_tcp = _aabb_min_distance(tcp_p, tcp_p, bmin, bmax)
                if min(d_ee, d_tcp) < 0.07:
                    continue
                center_w = 0.5 * (bmin + bmax)
                pose_c = self._world_to_curobo_pose(planner, arm_str, center_w)
                cuboids[f"obs_{oid}"] = {
                    "dims": [float(v) for v in dims],
                    "pose": pose_c,
                }
                injected.append(oid)

        world_cfg = WorldConfig.from_dict({"cuboid": cuboids})
        try:
            planner.motion_gen.update_world(world_cfg)
            if hasattr(planner, "motion_gen_batch") and planner.motion_gen_batch is not None:
                planner.motion_gen_batch.update_world(world_cfg)
        except Exception as exc:
            print(f"[SimHarness] WARNING: cuRobo update_world failed ({type(exc).__name__}: {exc}); falling back.", flush=True)
            return []
        return injected

    @staticmethod
    def _is_static_fixture(obj: DiscoveredObject) -> bool:
        """Determine whether an actor is a truly static/kinematic fixture using SAPIEN/PhysX dynamics."""
        import sapien.physx as px

        if obj.actor_type == "ArticulationActor":
            return False
        ent = getattr(obj.wrapper, "actor", obj.wrapper)
        if not hasattr(ent, "get_components"):
            return False
        has_static = False
        for comp in ent.get_components():
            if isinstance(comp, px.PhysxRigidDynamicComponent):
                is_kin = bool(comp.kinematic() if callable(comp.kinematic) else comp.kinematic)
                mass = float(comp.mass() if callable(comp.mass) else comp.mass)
                if (not is_kin) and mass > 0.0:
                    return False  # Dynamic movable rigid body (e.g. procedural box, sphere, or graspable mesh)
                has_static = True
            elif isinstance(comp, px.PhysxRigidStaticComponent):
                has_static = True
        return has_static

    def _compute_exempt_oids_for_tool(self, tool_name: str, args: Dict[str, Any]) -> set[str]:
        """Task-agnostically exempt all dynamic movable rigid bodies, held objects, and close-contact goal fixtures."""
        exempt: set[str] = set()
        if args.get("object_id"):
            exempt.add(str(args["object_id"]))

        # Exempt every dynamic movable body based on actual SAPIEN/PhysX dynamics (never relies on contact_points count)
        for oid, obj in self.objects.items():
            if not self._is_static_fixture(obj):
                exempt.add(oid)

        # Always exempt any object currently held/contacting either gripper
        per_obj_contacts, _ = _extract_contacts_by_identity(self.task_env, self.objects)
        for oid, cinfo in per_obj_contacts.items():
            if cinfo.get("left_gripper") or cinfo.get("right_gripper"):
                exempt.add(oid)

        # For `place_object` and `move_to_pose`, exempt any static fixture whose coarse AABB is within
        # 12 cm of the goal target (or TCP goal), preventing coarse-AABB false rejections on hollow fixtures
        if tool_name in ("place_object", "move_to_pose") and args.get("target_pose"):
            tp = np.asarray(args["target_pose"][:3], dtype=np.float64)
            pts_check = [tp]
            if tool_name == "move_to_pose" and len(args["target_pose"]) >= 7:
                import transforms3d as t3d

                R = t3d.quaternions.quat2mat([float(v) for v in args["target_pose"][3:7]])
                pts_check.append(tp + R @ np.array([0.12, 0.0, 0.0]))
            for oid, obj in self.objects.items():
                obb = _compute_world_obb(obj)
                if obb is None:
                    continue
                if any(_aabb_min_distance(pt, pt, obb["aabb_min"], obb["aabb_max"]) < 0.12 for pt in pts_check):
                    exempt.add(oid)

        # For `grasp_object`, exempt any static fixture whose coarse AABB overlaps/touches the target object
        if tool_name == "grasp_object" and args.get("object_id") in self.objects:
            t_obb = _compute_world_obb(self.objects[str(args["object_id"])])
            if t_obb is not None:
                for oid, obj in self.objects.items():
                    if oid == str(args["object_id"]):
                        continue
                    o_obb = _compute_world_obb(obj)
                    if o_obb is not None and _aabb_min_distance(
                        t_obb["aabb_min"], t_obb["aabb_max"], o_obb["aabb_min"], o_obb["aabb_max"]
                    ) < 0.06:
                        exempt.add(oid)
        return exempt

    def execute_motion(self, tool_name: str, args: Dict[str, Any], reference_node: Optional[int] = None) -> Dict[str, Any]:
        if self.tree is None:
            return self.exec_primitive(tool_name, args)
        object_id = args.get("object_id")
        obj = self.objects.get(object_id)
        pose = obj.wrapper.get_pose() if obj is not None else None
        source_pose = [*map(float, pose.p), *map(float, pose.q)] if pose is not None else None
        controls: list = []
        if reference_node is not None:
            args = deepcopy(args)
            ref_pose = self.tree.node(reference_node).get("source_object_pose")
            if tool_name == "grasp_object" and ref_pose and source_pose and args.get("grasp_pose_xyz_wxyz"):
                from transforms3d.quaternions import mat2quat, quat2mat

                args.pop("grasp_candidate_id", None)
                rotation = quat2mat(source_pose[3:]) @ quat2mat(ref_pose[3:]).T
                for key in ("pre_grasp_pose_xyz_wxyz", "grasp_pose_xyz_wxyz"):
                    old = np.asarray(args[key], dtype=float)
                    point = np.asarray(source_pose[:3]) + rotation @ (old[:3] - ref_pose[:3])
                    args[key] = [*point.tolist(), *mat2quat(rotation @ quat2mat(old[3:])).tolist()]
            if tool_name == "place_object" and args.get("target_object_id"):
                args.pop("target_pose", None)
        result = self.exec_primitive(tool_name, args, controls)
        entry = self.clean_stack[-1] if result.get("ok") else None
        node = self.tree.add(tool_name, args, result, entry, controls, source_pose)
        lineage = self.tree.lineage(self.tree.active)
        result.update(
            node_id=node["id"], active_node=self.tree.active, active_lineage=lineage,
            trajectory_ticks=sum(self.tree.node(item).get("native_ticks", 0) for item in lineage),
        )
        return result

    def checkout_trajectory(self, node_id: int) -> Dict[str, Any]:
        tree = self.tree
        if tree is None or not tree.node(node_id)["accepted"]:
            raise ValueError("Only the takeover and accepted motion nodes are playable checkpoints.")
        if node_id != tree.active:
            path = [tree.entries[node] for node in tree.lineage(node_id)[1:]]
            previous = self.clean_stack
            try:
                self._restore_clean_entries(path)
            except RuntimeError:
                self._restore_clean_entries(previous)
                raise
            tree.checkout(node_id)
            self._clear_grasp_candidates()
        return {"ok": True, "switched_branch": True, **self.get_scene_state(include_image=True)}

    def replay_trajectory_motion(self, node_id: int) -> Dict[str, Any]:
        tree = self.tree
        if tree is None:
            raise ValueError("Trajectory recording is disabled.")
        node = tree.node(node_id)
        if not node.get("motion_path"):
            return {"ok": False, "error": "The planner did not execute a native control for this node."}
        with gzip.open(tree.path.with_name(node["motion_path"]), "rt", encoding="utf-8") as stream:
            attempts = json.load(stream)
        parent = [tree.entries[n] for n in tree.lineage(node["parent"])[1:]]
        previous = self.clean_stack
        try:
            self._restore_clean_entries(parent)
            env = self.task_env
            observation = MotionObservation(env, str(node["args"]["arm"]))
            original_picture = env._take_picture
            env._take_picture = observation.sample
            try:
                observation.mark("Replay start", sample=True)
                for index, row in enumerate(next(attempt for attempt in reversed(attempts) if attempt), 1):
                    for part in row.values():
                        if part is not None and "position" in part:
                            for key in ("position", "velocity"):
                                part[key] = np.asarray(part[key])
                    ticks = max(control_length(part) for part in row.values())
                    env.take_dense_action(row, save_freq=max(1, ticks // 8))
                    observation.mark(f"Replay motion {index}")
            finally:
                env._take_picture = original_picture
            return {"ok": True, "replayed_node": node_id, **observation.payload(video=self.video_feedback, archive_clip=False)}
        finally:
            self._restore_clean_entries(previous)

    def exec_primitive(self, tool_name: str, args: Dict[str, Any], recorded_attempts: Optional[list] = None) -> Dict[str, Any]:
        """Atomically execute a native RoboTwin primitive with static obstacle awareness; auto-rollback on ANY failure."""
        if self.task_env is None:
            return {"ok": False, "error": "No active episode loaded."}
        trial_key = None
        if tool_name == "grasp_object" and "grasp_candidate_id" in args:
            candidate = self.grasp_candidates.get(str(args["grasp_candidate_id"]))
            profile = grasp_execution_profile(args)
            available = [
                int(token) for token, entry in self.grasp_candidates.items()
                if entry["arm"] == args.get("arm") and entry["object_id"] == args.get("object_id")
                and (token, *profile) not in self.rejected_grasp_candidates
            ]
            if candidate is None or any(candidate[key] != args.get(key) for key in ("object_id", "arm")):
                return {
                    "ok": False, "error": "Candidate not available for this object and arm at this checkpoint.",
                    "untried_grasp_ids": available,
                    "stack_depth": len(self.clean_stack),
                }
            trial_key = (str(args["grasp_candidate_id"]), *profile)
            if trial_key in self.rejected_grasp_candidates:
                return {
                    "ok": False,
                    "error": "This physical grasp already failed here. Select an untried candidate or reposition the object.",
                    "duplicate_failed_grasp": True,
                    "untried_grasp_ids": available,
                    "planning_failure": self.rejected_grasp_candidates[trial_key],
                    "stack_depth": len(self.clean_stack),
                }
            args = {**args, **candidate}
        if tool_name == "grasp_object" and args.get("lift_distance") is not None:
            distance = float(args["lift_distance"])
            if not np.isfinite(distance) or distance <= 0:
                return {"ok": False, "error": "lift_distance must be finite and positive.", "stack_depth": len(self.clean_stack)}
        if tool_name == "place_object" and args.get("support_surface") != "table":
            try:
                args = {**args, "target_pose": resolve_placement_target(self.objects, args)}
            except (TypeError, ValueError) as exc:
                return {"ok": False, "error": str(exc), "stack_depth": len(self.clean_stack)}
        if tool_name == "place_object" and args.get("require_task_success") and not args.get("is_open", True):
            return {"ok": False, "error": "require_task_success requires opening the gripper.", "stack_depth": len(self.clean_stack)}

        t0 = time.perf_counter()
        left_len_before = len(self.task_env.left_joint_path)
        right_len_before = len(self.task_env.right_joint_path)

        arm_str = str(args.get("arm", "")).lower()
        if arm_str not in ("left", "right"):
            return {"ok": False, "error": f"Invalid arm '{arm_str}'.", "stack_depth": len(self.clean_stack)}
        observation = MotionObservation(self.task_env, arm_str)
        phases: List[Dict[str, Any]] = []
        initial_contacts, _ = _extract_contacts_by_identity(self.task_env, self.objects)
        if tool_name == "place_object" and str(args.get("object_id")) in initial_contacts:
            oid = str(args["object_id"])
            if not initial_contacts[oid][f"{arm_str}_gripper"]:
                return {
                    "ok": False, "error": "Placement requires current contact with the selected gripper.",
                    "stack_depth": len(self.clean_stack),
                    "planning_failure": [{"stage": "verify_motion_quality",
                                          "quality_failures": [{"code": "placement_without_object", "object_id": oid}]}],
                }
        target_ids = [
            oid for oid, contact in initial_contacts.items()
            if oid == args.get("object_id") or contact.get(f"{arm_str}_gripper")
        ]

        def describe_effect(label: str, state: Dict[str, Any]) -> None:
            if target_ids:
                tracked = state["objects"]
                effect = {
                    "phase": label,
                    "objects": {
                        oid: {
                            "xyz": [round(v, 5) for v in tracked[oid]["xyz"]],
                            "gripper_contact": tracked[oid][f"{arm_str}_gripper"],
                            "contacting_fingers": tracked[oid][f"{arm_str}_fingers"],
                            "on_table": tracked[oid]["table"],
                            "other_objects": tracked[oid]["other_objects"],
                        }
                        for oid in target_ids
                    },
                }
                point_id = args.get("functional_point_id")
                if tool_name == "place_object" and isinstance(point_id, int):
                    item = self.objects[args["object_id"]].wrapper
                    point = item.get_functional_point(point_id, "list")
                    if point is not None:
                        effect["functional_point_xyz"] = [round(float(v), 5) for v in point[:3]]
                phases.append(effect)

        exempt_oids = self._compute_exempt_oids_for_tool(tool_name, args)
        injected_obstacles: List[str] = []
        used_obstacle_fallback = False
        if arm_str in ("left", "right") and tool_name != "set_gripper":
            injected_obstacles = self._sync_curobo_obstacles(arm_str, exempt_oids, table_only=False)

        self.task_env.plan_success = True
        self.task_env.need_plan = True
        self.task_env.save_data = False

        err_msg: Optional[str] = None
        ok = False
        stepped_physics = False
        diagnostics: List[Dict[str, Any]] = []

        def recover_failed_attempt() -> float:
            if stepped_physics:
                return self._restore_clean_prefix(len(self.clean_stack))
            started = time.perf_counter()
            self.task_env.left_joint_path = self.task_env.left_joint_path[:left_len_before]
            self.task_env.right_joint_path = self.task_env.right_joint_path[:right_len_before]
            self.task_env.plan_success = True
            return (time.perf_counter() - started) * 1000.0

        try:
            def _attempt_once() -> Tuple[bool, Optional[str]]:
                nonlocal stepped_physics
                stepped_physics = False
                obstacle_mode = "table_only" if used_obstacle_fallback or not injected_obstacles else "static_fixtures"
                attempt: Dict[str, Any] = {"obstacle_mode": obstacle_mode}
                diagnostics.append(attempt)
                recorded_controls = []
                if recorded_attempts is not None:
                    recorded_attempts.append(recorded_controls)
                try:
                    act_tuple, build_err = build_primitive_action(self.task_env, self.objects, tool_name, args)
                except AssertionError as exc:
                    if tool_name != "grasp_object" or "target_pose cannot be None" not in str(exc):
                        raise
                    attempt["stage"] = "resolve_grasp_pose"
                    return False, "RoboTwin did not produce a grasp pose for the requested contact points."
                if build_err is not None:
                    attempt["stage"] = "tool_parameters"
                    return False, build_err
                if act_tuple is None or act_tuple[0] is None or not act_tuple[1]:
                    attempt["stage"] = "build_native_actions"
                    return False, f"{tool_name} returned no native actions."
                for sub_act in act_tuple[1]:
                    if sub_act.action == "move" and sub_act.target_pose is None:
                        attempt["stage"] = "resolve_target_pose"
                        return False, f"{tool_name} did not produce a target pose."
                failures: List[Dict[str, Any]] = []
                env = self.task_env
                take_dense_action = env.take_dense_action
                take_picture = env._take_picture
                phase_index = 0
                before = object_motion_state(env, self.objects, arm_str)
                after_phases = []
                previous = preceding_placement(self.clean_stack, arm_str)
                supported_release_failed = False

                def observe_dense_action(control_seq: Dict[str, Any], save_freq: int = -1):
                    nonlocal stepped_physics, phase_index, supported_release_failed
                    native = act_tuple[1][phase_index]
                    phase_index += 1
                    gripper_action = native.action == "gripper"
                    closing = gripper_action and native.target_gripper_pos < 0.5
                    releasing = gripper_action and not closing
                    native_label = native.action
                    if native.action == "gripper":
                        native_label = f"gripper {native.target_gripper_pos:.2f}"
                    label = f"Try {len(diagnostics)} / {phase_index} {native_label}"
                    if not stepped_physics:
                        observation.mark(f"Before try {len(diagnostics)}", sample=True)
                        describe_effect(f"before try {len(diagnostics)}", before)
                    stepped_physics = True
                    control_lengths = [control_length(control) for control in control_seq.values()]
                    # Capture the whole submove at a bounded sampling rate. The simulator still
                    # executes every control step, and the recorder does not write task data.
                    sample_every = max(1, max(control_lengths, default=1) // 8)
                    def sample_motion() -> None:
                        observation.sample()
                        if tool_name in SAMPLED_MOVES:
                            after_phases.append({
                                "action": "sample",
                                "state": object_motion_state(env, self.objects, arm_str),
                                "closing": closing, "releasing": releasing,
                            })

                    env._take_picture = sample_motion
                    executed = max(control_lengths, default=0)
                    try:
                        if tool_name == "place_object" and args.get("support_surface") == "table" and phase_index == 2:
                            # Keep the exact prefix executed before contact for deterministic replay.
                            total = max(control_lengths)
                            contacts, _ = _extract_contacts_by_identity(env, self.objects)
                            executed = 0
                            for start in range(0, total, 5):
                                end = min(start + 5, total)
                                block = {key: control_slice(value, start, end) for key, value in control_seq.items()}
                                take_dense_action(block, save_freq=None)
                                executed = end
                                if start // 5 % max(1, sample_every // 5) == 0:
                                    observation.sample()
                                contacts, _ = _extract_contacts_by_identity(env, self.objects)
                                if contacts[args["object_id"]]["table"]:
                                    break
                            if executed < total:
                                paths = getattr(env, f"{arm_str}_joint_path")
                                paths[-1] = control_slice(paths[-1], 0, executed)
                            supported_release_failed = not contacts[args["object_id"]]["table"]
                            env.plan_success = not supported_release_failed
                            observation.sample()
                            done = True
                        else:
                            done = take_dense_action(control_seq, save_freq=sample_every)
                    finally:
                        env._take_picture = take_picture
                    if recorded_attempts is not None:
                        recorded_controls.append(deepcopy({
                            key: control_slice(part, 0, executed) for key, part in control_seq.items()
                        }))
                    observation.mark(label)
                    after = object_motion_state(env, self.objects, arm_str)
                    after_phases.append({
                        "action": native.action, "state": after, "closing": closing, "releasing": releasing,
                    })
                    describe_effect(label, after)
                    if (
                        tool_name == "place_object" and phase_index == 1
                        and args.get("support_surface") != "table"
                        and after["objects"][args["object_id"]][f"{arm_str}_gripper"]
                    ):
                        # The object may settle in the fingers while approaching. Rebuild the
                        # final target from the observed grasp and replay the resulting joint path.
                        corrected, error = build_primitive_action(env, self.objects, tool_name, args)
                        if error is None and corrected is not None:
                            act_tuple[1][1].target_pose = corrected[1][1].target_pose
                    if tool_name == "grasp_object" and args.get("lift_after_grasp") and phase_index == len(act_tuple[1]) - 1:
                        width = object_grasp_scale(self.objects[args["object_id"]])
                        lift_pose = list(getattr(env.robot, f"get_{arm_str}_ee_pose")())
                        lift_pose[2] += float(args.get("lift_distance", width * 1.25))
                        table = _tabletop_bounds(env)
                        if table:
                            lower, upper = np.asarray(table["min_xy"]), np.asarray(table["max_xy"])
                            box = _compute_world_obb(self.objects[args["object_id"]])
                            overhang = box is not None and (
                                np.any(box["aabb_min"][:2] < lower) or np.any(box["aabb_max"][:2] > upper)
                            )
                            if args.get("lift_toward_workspace", overhang):
                                obj_xy = np.asarray(after["objects"][args["object_id"]]["xyz"][:2])
                                inward = (lower + upper) / 2 - obj_xy
                                distance = float(np.linalg.norm(inward))
                                if distance > 0:
                                    lift_pose[:2] = (np.asarray(lift_pose[:2]) + inward * min(width, distance) / distance).tolist()
                        act_tuple[1][-1].target_pose = lift_pose
                    return done

                env.take_dense_action = observe_dense_action
                try:
                    with _observe_plan_path(env.robot, arm_str, failures):
                        res = env.move(act_tuple)
                finally:
                    env.take_dense_action = take_dense_action
                if supported_release_failed:
                    attempt["stage"] = "verify_motion_quality"
                    attempt["quality_failures"] = [{"code": "table_contact_missing_before_open", "object_id": args["object_id"]}]
                    return False, "Stopped before opening because the object did not establish table support."
                if res and env.plan_success:
                    quality_failures = inspect_primitive_quality(
                        tool_name, args, arm_str, before, after_phases, self.objects,
                        previous,
                    )
                    if quality_failures:
                        attempt["stage"] = "verify_motion_quality"
                        attempt["quality_failures"] = quality_failures
                        codes = ", ".join(issue["code"] for issue in quality_failures)
                        return False, f"{tool_name} rejected by motion checks: {codes}."
                    if tool_name == "place_object" and args.get("require_task_success") and not env.check_success():
                        attempt["stage"] = "verify_task_success"
                        return False, "Released the object but the task predicate remained false. The original grasp was restored."
                    return True, None
                attempt["stage"] = "plan_path" if failures else "execute_native_actions"
                attempt["failed_moves"] = failures
                return False, f"{tool_name} did not complete ({attempt['stage']})."

            ok, err_msg = _attempt_once()

            # Retry once in the table-only planner world if fixture proxies were injected.
            if (
                (not ok)
                and injected_obstacles
                and diagnostics[-1].get("stage") in (
                    "resolve_grasp_pose", "resolve_target_pose", "plan_path", "execute_native_actions",
                )
                and tool_name in ("grasp_object", "place_object", "move_to_pose", "move_by_displacement")
                and arm_str in ("left", "right")
            ):
                recover_failed_attempt()
                self._sync_curobo_obstacles(arm_str, set(), table_only=True)
                used_obstacle_fallback = True
                ok, err_msg = _attempt_once()
        except Exception as exc:
            err_msg = f"{tool_name} raised exception: {type(exc).__name__}: {exc}"
        finally:
            # Always restore table-only world cleanly if obstacles were injected so read-only queries aren't polluted
            if injected_obstacles and arm_str in ("left", "right"):
                self._sync_curobo_obstacles(arm_str, set(), table_only=True)

        elapsed = time.perf_counter() - t0

        if not ok:
            rb_ms = recover_failed_attempt()
            if trial_key is not None and diagnostics and diagnostics[-1].get("stage") in ("verify_motion_quality", "plan_path"):
                self.rejected_grasp_candidates[trial_key] = diagnostics
            if observation.frames:
                observation.mark("Restored checkpoint", sample=True)
                describe_effect("restored checkpoint", object_motion_state(self.task_env, self.objects, arm_str))
            state = self.get_scene_state(include_image=True)
            return {
                "ok": False,
                "rolled_back": True,
                "rollback_ms": round(rb_ms, 3),
                "elapsed_sec": round(elapsed, 3),
                "injected_obstacles": injected_obstacles,
                "obstacle_fallback": used_obstacle_fallback,
                "error": err_msg or "Unknown planning failure.",
                "planning_failure": diagnostics,
                "motion_phases": phases,
                **state,
                **observation.payload(video=self.video_feedback, archive_clip=self.tree is None),
            }

        # Success: cache exact planned joint paths and push onto pruned clean stack
        cached_left = deepcopy(self.task_env.left_joint_path[left_len_before:])
        cached_right = deepcopy(self.task_env.right_joint_path[right_len_before:])
        step_idx = len(self.clean_stack) + 1
        self.clean_stack.append(
            CleanActionEntry(
                step_idx=step_idx,
                tool_name=tool_name,
                args=deepcopy(args),
                cached_left_paths=cached_left,
                cached_right_paths=cached_right,
                elapsed_sec=elapsed,
            )
        )
        self._clear_grasp_candidates()

        state = self.get_scene_state(include_image=True)
        if tool_name == "grasp_object":
            selected_object = state["scene_state"]["objects"][str(args["object_id"])]
            state["grasp_contact"] = selected_object["contacts"][f"{arm_str}_gripper"]
        return {
            "ok": True,
            "rolled_back": False,
            "step_idx": step_idx,
            "elapsed_sec": round(elapsed, 3),
            "injected_obstacles": injected_obstacles,
            "obstacle_fallback": used_obstacle_fallback,
            "check_success": bool(state["scene_state"]["check_success"]),
            "motion_phases": phases,
            **state,
            **observation.payload(video=self.video_feedback, archive_clip=self.tree is None),
        }

    def rollback(self, to_step: int) -> Dict[str, Any]:
        """Prune the branch and replay the surviving prefix from the takeover state."""
        if self.task_env is None or not self.checkpoints:
            return {"ok": False, "error": "No active episode checkpoints."}

        prev_depth = len(self.clean_stack)
        target = int(to_step)
        if target < 0 or target > prev_depth:
            return {
                "ok": False,
                "error": f"Invalid to_step={target}. Valid checkpoint range: [0, {prev_depth}].",
            }

        tree_node = self.tree.lineage(self.tree.active)[target] if self.tree is not None else None
        rb_ms = self._restore_clean_prefix(target) if target != prev_depth else 0.0
        if tree_node is not None:
            self.tree.checkout(tree_node)
        if target != prev_depth:
            self._clear_grasp_candidates()

        state = self.get_scene_state(include_image=True)
        return {
            "ok": True,
            "rolled_back_to": target,
            "dropped_steps": prev_depth - target,
            "rollback_ms": round(rb_ms, 3),
            **state,
        }

    def get_clean_tool_trace(self) -> List[Dict[str, Any]]:
        return [
            {
                "step_idx": e.step_idx,
                "tool_name": e.tool_name,
                "args": deepcopy(e.args),
                "elapsed_sec": round(e.elapsed_sec, 3),
            }
            for e in self.clean_stack
        ]
