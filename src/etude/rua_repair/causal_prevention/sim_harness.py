"""Task-agnostic privileged simulator harness for atomic recovery primitives.

Discard failed motion paths and rebuild the clean prefix in a fresh physics scene
when a failed or reverted action has advanced the simulator. Keep native cuRobo
paths for the independent Pass 2 recording.
"""

from __future__ import annotations

import base64
import io
import json
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from etude.sim.robotwin_env import build_task_args, capture_head_rgb, create_task_env
from .scene_introspect import (
    DiscoveredObject,
    _aabb_min_distance,
    _arm_shoulder_xyz,
    _base_horizontal_distance,
    _compute_world_obb,
    _extract_contacts_by_identity,
    capture_initial_object_refs,
    compute_geometry,
    compute_safe_place_poses,
    discover_scene_objects,
    get_object_details,
    get_scene_state_summary,
    grasp_status,
    gripper_telemetry,
    native_grasp_plan,
    plan_pose_sequence,
    resolve_placement_target,
)

_STEPS_KEY = "_plan_steps"


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_task_full_description(sim_root: Path, task_name: str) -> str:
    """Read RoboTwin's canonical 1-sentence `full_description` for `task_name` (task-agnostic, zero LLM)."""
    desc_path = Path(sim_root) / "description" / "task_instruction" / f"{task_name}.json"
    if not desc_path.is_file():
        return ""
    try:
        data = json.loads(desc_path.read_text(encoding="utf-8"))
        return str(data.get("full_description") or "").strip()
    except Exception:
        return ""


def _build_reference_9grid_b64(frames: Sequence[np.ndarray], cell_wh: Tuple[int, int] = (320, 240)) -> Optional[str]:
    """Sample 9 chronological milestones from a reference rollout and stitch a clean 3x3 labeled JPEG grid."""
    if not frames:
        return None
    n = len(frames)
    idxs = np.linspace(0, n - 1, num=9, dtype=int).tolist()
    cw, ch = int(cell_wh[0]), int(cell_wh[1])
    pad = 4
    grid = np.full((3 * ch + 4 * pad, 3 * cw + 4 * pad, 3), 240, dtype=np.uint8)

    for slot, fi in enumerate(idxs):
        r, c = divmod(slot, 3)
        img = np.asarray(frames[fi], dtype=np.uint8)
        if img.shape[1] != cw or img.shape[0] != ch:
            img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        else:
            img = img.copy()

        label = f"{slot + 1}/9"
        if slot == 0:
            label = "1/9 START"
        elif slot == 8:
            label = "9/9 GOAL"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.55, 2)
        bg_color = (20, 110, 40) if slot == 8 else (20, 20, 20)
        cv2.rectangle(img, (4, 4), (tw + 14, th + 14), bg_color, thickness=-1)
        cv2.putText(img, label, (9, th + 9), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        y0 = pad + r * (ch + pad)
        x0 = pad + c * (cw + pad)
        grid[y0 : y0 + ch, x0 : x0 + cw] = img

    return _encode_jpeg_b64(grid, quality=88)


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
    snapshot_after: SimSnapshot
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


def _actions_from_steps(arm: Any, steps: Sequence[Dict[str, Any]]) -> List[Any]:
    """Rebuild native RoboTwin actions from a resolved, cached step list (identical in Pass 1 and Pass 2)."""
    from envs.utils import Action

    actions: List[Any] = []
    for step in steps:
        if step["kind"] == "move":
            kwargs: Dict[str, Any] = {}
            if step.get("constraint") is not None:
                kwargs["constraint_pose"] = list(step["constraint"])
            actions.append(Action(arm, "move", target_pose=[float(v) for v in step["pose"]], **kwargs))
        else:
            pos = float(step["pos"])
            actions.append(Action(arm, "open" if pos >= 0.5 else "close", target_gripper_pos=pos))
    return actions


def build_primitive_action(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    tool_name: str,
    args: Dict[str, Any],
) -> Tuple[Any, Optional[str]]:
    """Translate a generic tool call into RoboTwin's native `(ArmTag, list[Action])` tuple.

    When the harness has resolved a primitive into explicit steps (`_plan_steps`), the same action
    structure is rebuilt in every pass, so cached planner paths are consumed one-to-one.
    """
    from envs.utils import ArmTag

    arm_str = str(args.get("arm", "")).lower()
    if arm_str not in ("left", "right"):
        return None, f"Invalid arm '{arm_str}'. Must be 'left' or 'right'."
    arm = ArmTag(arm_str)

    if args.get(_STEPS_KEY):
        return (arm, _actions_from_steps(arm, args[_STEPS_KEY])), None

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
            return (arm, actions), None
        cp_id = args.get("contact_point_id", None)
        if cp_id is not None:
            cp_id = [int(x) for x in cp_id] if isinstance(cp_id, list) else int(cp_id)
        act_tuple = task_env.grasp_actor(
            objects[oid].wrapper,
            arm_tag=arm,
            pre_grasp_dis=pre_grasp_dis,
            grasp_dis=grasp_dis,
            gripper_pos=gripper_pos,
            contact_point_id=cp_id,
        )
        return act_tuple, None

    if tool_name == "place_object":
        oid = str(args["object_id"])
        if oid not in objects:
            return None, f"Unknown object_id '{oid}'. Valid: {sorted(objects.keys())}"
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
        self.use_explicit_fallback: bool = False
        self.snapshot_smoke_metrics: Optional[Dict[str, Any]] = None
        # Set when the live scene was restored with PhysX unpack (contact caches may differ from a fresh
        # replay). The next physics-advancing call rebuilds the clean prefix first to keep Pass-2 parity.
        self._contact_cache_dirty: bool = False
        self._settled_cache: Optional[Tuple[Any, Dict[str, Any]]] = None
        self._ref_demo_cache: Dict[Tuple[str, int], Optional[str]] = {}

    def _capture_reference_demo_9grid(
        self,
        task_name: str,
        seed: int,
        max_attempts: int = 3,
    ) -> Tuple[Optional[str], float]:
        """Run RoboTwin's official `play_once()` on `(task_name, seed)` (up to 3 tries) and stitch a 3x3 9-frame grid.

        TODO: Once the end-to-end pipeline is validated, move this 9-frame reference capture into
        Step 1 `collect_base_rollouts.py` (which already runs `play_once()` during solvability checking)
        and load the saved image directly here to eliminate redundant Step 3 `play_once()` overhead.
        """
        key = (str(task_name), int(seed))
        if key in self._ref_demo_cache:
            return self._ref_demo_cache[key], 0.0

        t0 = time.perf_counter()
        ref_b64: Optional[str] = None
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            try:
                self._ensure_env(task_name=task_name, seed=seed)
                env = self.task_env
                env.need_plan = True
                env.save_data = True
                env.save_freq = 15
                env.plan_success = True
                env.eval_success = False
                env.FRAME_IDX = 0

                frames: List[np.ndarray] = [capture_head_rgb(env)]
                orig_tp = env._take_picture

                def _head_only_picture() -> None:
                    if not env.save_data:
                        return
                    frames.append(capture_head_rgb(env))
                    env.FRAME_IDX += 1

                env._take_picture = _head_only_picture
                try:
                    env.play_once()
                finally:
                    env._take_picture = orig_tp
                    env.save_data = False
                    env.need_plan = True

                if env.plan_success and env.check_success():
                    frames.append(capture_head_rgb(env))
                    ref_b64 = _build_reference_9grid_b64(frames)
                    break
            except Exception as exc:
                print(
                    f"[SimHarness] WARNING: reference play_once() attempt {attempt}/{max_attempts} failed "
                    f"for {task_name} seed={seed}: {exc}",
                    flush=True,
                )

        if len(self._ref_demo_cache) >= 8:
            self._ref_demo_cache.pop(next(iter(self._ref_demo_cache)))
        self._ref_demo_cache[key] = ref_b64
        return ref_b64, time.perf_counter() - t0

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
        include_reference_demo: bool = True,
    ) -> Dict[str, Any]:
        """Reset env to `seed`, silently replay `executed_actions[:t_start]`, and snapshot `S_0`."""
        t0 = time.perf_counter()
        ref_demo_b64: Optional[str] = None
        ref_demo_sec = 0.0
        if include_reference_demo:
            ref_demo_b64, ref_demo_sec = self._capture_reference_demo_9grid(task_name=task_name, seed=seed)
        task_full_desc = _load_task_full_description(self.sim_root, task_name)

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
        self._contact_cache_dirty = False
        self._settled_cache = None

        state = self.get_scene_state(include_image=True)
        return {
            "ok": True,
            "task_name": task_name,
            "seed": int(seed),
            "t_start": self.t_start,
            "setup_sec": round(setup_sec, 3),
            "replay_sec": round(replay_sec, 3),
            "reference_demo_sec": round(ref_demo_sec, 3),
            "total_reset_sec": round(time.perf_counter() - t0, 3),
            "s0_capture_ms": round(s0.capture_ms, 3),
            "stack_depth": 0,
            "task_full_description": task_full_desc,
            "reference_demo_9grid_b64": ref_demo_b64,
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
        self._contact_cache_dirty = True  # S_0 was restored via unpack; rebuild before stepping physics
        self._settled_cache = None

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
        settled = self.check_settled_success() if summary.get("check_success") else {"settled_check_success": False}
        summary["settled_check_success"] = bool(settled.get("settled_check_success", False))
        if settled.get("settle_diagnostics"):
            summary["settle_diagnostics"] = settled["settle_diagnostics"]
        out: Dict[str, Any] = {
            "stack_depth": len(self.clean_stack),
            "scene_state": summary,
        }
        if include_image:
            rgb = capture_head_rgb(self.task_env)
            out["head_rgb_b64"] = _encode_jpeg_b64(rgb)
        return out

    def _state_key(self) -> Tuple[int, int]:
        return (len(self.clean_stack), id(self.checkpoints[-1]) if self.checkpoints else 0)

    def check_settled_success(self, settle_steps: int = 60, force: bool = False) -> Dict[str, Any]:
        """Non-destructive stability check of task success.

        Only runs when the raw `check_success()` is True (or `force`). Steps physics `settle_steps`
        ticks with all drive targets held, then requires: raw success still True, no closed gripper
        grasping a task object, and every dynamic task object nearly at rest. The scene is restored with
        PhysX unpack and flagged so the next physics-advancing call first rebuilds the clean prefix in a
        fresh scene (drift-free Pass-1/Pass-2 parity).
        """
        if self.task_env is None:
            return {"settled_check_success": False}
        env = self.task_env
        raw = bool(env.check_success())
        if not raw and not force:
            return {"settled_check_success": False, "raw_check_success": False}
        key = self._state_key()
        if self._settled_cache is not None and self._settled_cache[0] == key:
            return dict(self._settled_cache[1])
        import sapien.physx as px

        snap = capture_snapshot(env, include_explicit_fallback=True)
        robot = env.robot
        entities = []
        for attr in ("left_entity", "right_entity"):
            ent = getattr(robot, attr, None)
            if ent is not None and all(ent is not e for e in entities):
                entities.append(ent)
        qf_fn = getattr(robot, "_entity_qf", None)
        try:
            for _ in range(int(settle_steps)):
                if qf_fn is not None:
                    for ent in entities:
                        qf_fn(ent)
                env.scene.step()
            after = bool(env.check_success())
            contacts, _ = _extract_contacts_by_identity(env, self.objects)
            clamped = sorted(
                f"{oid}:{arm}"
                for oid in self.objects
                for arm in ("left", "right")
                if grasp_status(env, self.objects, oid, arm, contacts=contacts)["grasped"]
            )
            max_speed = 0.0
            for obj in self.objects.values():
                ent = getattr(obj.wrapper, "actor", obj.wrapper)
                if not hasattr(ent, "get_components"):
                    continue
                for comp in ent.get_components():
                    if isinstance(comp, px.PhysxRigidDynamicComponent):
                        kin = comp.kinematic() if callable(comp.kinematic) else comp.kinematic
                        if not kin:
                            max_speed = max(max_speed, float(np.linalg.norm(comp.get_linear_velocity())))
            settled = bool(after and not clamped and max_speed < 0.05)
            result = {
                "settled_check_success": settled,
                "raw_check_success": raw,
                "settle_diagnostics": {
                    "check_success_after_settle": after,
                    "objects_still_grasped": clamped,
                    "max_object_speed_mps": round(max_speed, 4),
                    "settle_steps": int(settle_steps),
                },
            }
        finally:
            restore_snapshot(env, snap, force_explicit=self.use_explicit_fallback)
            self._contact_cache_dirty = True
        self._settled_cache = (self._state_key(), dict(result))
        return result

    def _ensure_clean_contact_state(self) -> float:
        """Rebuild the current clean prefix in a fresh scene if an unpack restore left stale contact caches."""
        if not self._contact_cache_dirty or self.task_env is None:
            return 0.0
        ms = self._restore_clean_prefix(len(self.clean_stack))
        self._contact_cache_dirty = False
        return ms

    def get_object_details(self, object_id: str) -> Dict[str, Any]:
        if self.task_env is None:
            return {"error": "No active episode loaded."}
        return get_object_details(self.task_env, self.objects, object_id)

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
        self._contact_cache_dirty = False
        self._settled_cache = None
        return time.perf_counter() - t0

    def _restore_clean_prefix(self, depth: int) -> float:
        """Rebuild the branch from native cached paths in a fresh contact scene."""
        started = time.perf_counter()
        prefix = self.clean_stack[:depth]
        self.fresh_reset_to_t_start()
        env = self.task_env
        env.need_plan = False
        env.save_data = False
        env.left_joint_path = [deepcopy(path) for entry in prefix for path in entry.cached_left_paths]
        env.right_joint_path = [deepcopy(path) for entry in prefix for path in entry.cached_right_paths]
        env.left_cnt = env.right_cnt = 0
        checkpoints = [capture_snapshot(env)]
        try:
            for entry in prefix:
                action, error = build_primitive_action(env, self.objects, entry.tool_name, entry.args)
                if error or action is None or not env.move(action) or not env.plan_success:
                    raise RuntimeError(f"Cannot reconstruct clean checkpoint {entry.step_idx}: {error or entry.tool_name}")
                checkpoints.append(capture_snapshot(env))
            if env.left_cnt != len(env.left_joint_path) or env.right_cnt != len(env.right_joint_path):
                raise RuntimeError("Clean checkpoint did not consume all cached planner paths")
        finally:
            env.need_plan = True
        for entry, snapshot in zip(prefix, checkpoints[1:]):
            entry.snapshot_after = snapshot
        self.clean_stack = prefix
        self.checkpoints = checkpoints
        return (time.perf_counter() - started) * 1000.0

    def compute_geometry(self, op: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run read-only geometry and IK in the same planner world as tool execution."""
        params = dict(params or {})
        if self.task_env is not None and op == "align_ee_for_object_target":
            try:
                params = {**params, "target_pose": resolve_placement_target(self.objects, params)}
            except (TypeError, ValueError) as exc:
                return {"error": str(exc)}
        synced_arms: List[str] = []
        if self.task_env is not None and op in (
            "propose_obb_grasps",
            "align_ee_for_object_target",
            "preview_grasp_candidates",
            "propose_reorient_handover",
            "propose_pull_closer",
        ):
            arm_str = str(params.get("arm", "")).lower()
            if op == "propose_reorient_handover" or arm_str in ("auto", ""):
                synced_arms = ["left", "right"]
            elif arm_str in ("left", "right"):
                synced_arms = [arm_str]
            proxy = "place_object" if op in ("align_ee_for_object_target", "propose_reorient_handover") else "grasp_object"
            exempt = self._compute_exempt_oids_for_tool(proxy, params)
            for a in synced_arms:
                self._sync_curobo_obstacles(a, exempt, table_only=False)

        def _score(r: Any) -> int:
            if not isinstance(r, dict) or "error" in r:
                return -1
            if op == "align_ee_for_object_target":
                return int(bool(r.get("reachable", False)))
            return int(r.get("num_feasible", 0) or 0)

        try:
            res = compute_geometry(op=op, params=params, task_env=self.task_env, objects=self.objects, init_refs=self.init_refs)
            # Symmetric coarse-AABB fallback for read-only IK checks when a close-contact fixture blocks everything
            if synced_arms and op != "preview_grasp_candidates" and _score(res) == 0:
                for a in synced_arms:
                    self._sync_curobo_obstacles(a, set(), table_only=True)
                res_fb = compute_geometry(op=op, params=params, task_env=self.task_env, objects=self.objects, init_refs=self.init_refs)
                if isinstance(res_fb, dict):
                    res_fb["obstacle_fallback_checked"] = True
                    if _score(res_fb) > 0:
                        res = res_fb
                    elif isinstance(res, dict):
                        res["obstacle_fallback_checked"] = True
            return res
        finally:
            for a in synced_arms:
                self._sync_curobo_obstacles(a, set(), table_only=True)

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
                    float(0.74 + float(getattr(self.task_env, "table_z_bias", 0.0)) - planner.robot_origion_pose.p[2]),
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
        """Objects that must NOT be injected as planner obstacles for this tool call.

        Exempt: the manipulated object, anything touching a gripper (held objects), objects resting
        against the held/target object, fixtures near the placement goal (`place_object` /
        `move_to_pose`), and objects touching/next to the grasp target (`grasp_object`). All other
        objects, static fixtures and unrelated dynamic bodies alike (e.g. already-stacked blocks), stay
        protected as cuboid obstacles; a table-only retry still exists when the coarse boxes block everything.
        """
        exempt: set[str] = set()
        target_oid = str(args["object_id"]) if args.get("object_id") else None
        if target_oid:
            exempt.add(target_oid)

        per_obj_contacts, _ = _extract_contacts_by_identity(self.task_env, self.objects)
        held = {oid for oid, c in per_obj_contacts.items() if c.get("left_gripper") or c.get("right_gripper")}
        exempt |= held
        for oid in list(held) + ([target_oid] if target_oid in per_obj_contacts else []):
            exempt.update(per_obj_contacts.get(oid, {}).get("other_objects", []))

        # For `place_object` and `move_to_pose`, exempt any object whose coarse AABB is within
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

        # For `grasp_object`, exempt any object whose coarse AABB overlaps/touches the target object
        if tool_name == "grasp_object" and target_oid in self.objects:
            t_obb = _compute_world_obb(self.objects[target_oid])
            if t_obb is not None:
                for oid, obj in self.objects.items():
                    if oid == target_oid:
                        continue
                    o_obb = _compute_world_obb(obj)
                    if o_obb is not None and _aabb_min_distance(
                        t_obb["aabb_min"], t_obb["aabb_max"], o_obb["aabb_min"], o_obb["aabb_max"]
                    ) < 0.06:
                        exempt.add(oid)
        return exempt

    # ------------------------------------------------------------------------------------------
    # Primitive resolution (need_plan=True only): explicit, pre-verified step lists
    # ------------------------------------------------------------------------------------------

    @staticmethod
    def _move_steps(steps: Sequence[Dict[str, Any]]) -> List[Tuple[List[float], Optional[List[float]]]]:
        return [(list(s["pose"]), s.get("constraint")) for s in steps if s["kind"] == "move"]

    def _resolve_grasp_steps(
        self, args: Dict[str, Any], arm: str, attempt: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        env = self.task_env
        oid = str(args.get("object_id", ""))
        if oid not in self.objects:
            attempt["stage"] = "tool_parameters"
            return None, f"Unknown object_id '{oid}'. Valid: {sorted(self.objects.keys())}"
        pre_grasp_dis = float(args.get("pre_grasp_dis", 0.06))
        grasp_dis = float(args.get("grasp_dis", 0.0))
        gripper_pos = float(np.clip(float(args.get("gripper_pos", 0.0)), 0.0, 1.0))
        lift_dz = max(0.0, float(args.get("lift_dz", 0.0) or 0.0))
        pre_pose = args.get("pre_grasp_pose_xyz_wxyz")
        grasp_pose = args.get("grasp_pose_xyz_wxyz")
        steps: List[Dict[str, Any]] = []
        meta: Dict[str, Any] = {}
        if pre_pose is not None or grasp_pose is not None:
            if not all(
                isinstance(pose, (list, tuple)) and len(pose) == 7 and np.isfinite(np.asarray(pose, dtype=float)).all()
                for pose in (pre_pose, grasp_pose)
            ):
                attempt["stage"] = "tool_parameters"
                return None, "An explicit grasp requires both finite 7-D world poses from the geometry candidate."
            grasp_ee = [float(v) for v in grasp_pose]
            steps.append({"kind": "gripper", "pos": 1.0})
            steps.append({"kind": "move", "pose": [float(v) for v in pre_pose], "constraint": None})
            steps.append({"kind": "move", "pose": grasp_ee, "constraint": None})
            meta["grasp_mode"] = "explicit"
        else:
            native = native_grasp_plan(
                env, self.objects, oid, arm, pre_grasp_dis=pre_grasp_dis, grasp_dis=grasp_dis,
                contact_point_id=args.get("contact_point_id"),
            )
            if not native.get("ok"):
                attempt["stage"] = "resolve_grasp_pose"
                attempt["reason"] = native.get("reason")
                if native.get("solver_status"):
                    attempt["solver_status"] = native["solver_status"]
                return None, (
                    f"No feasible native contact-point grasp ({native.get('reason')}). Use "
                    "compute_geometry(op='propose_obb_grasps') and pass one candidate's poses."
                )
            commanded = float(env.robot.get_left_gripper_val() if arm == "left" else env.robot.get_right_gripper_val())
            if commanded < 0.98:
                steps.append({"kind": "gripper", "pos": 1.0})
            steps.append({"kind": "move", "pose": list(native["pre_grasp_pose"]), "constraint": None})
            grasp_ee = list(native["grasp_pose"])
            if not native.get("single_move"):
                steps.append({
                    "kind": "move", "pose": grasp_ee,
                    "constraint": [1, 1, 1, 0, 0, 0] if native.get("constrained") else None,
                })
            meta.update(
                grasp_mode="native",
                contact_point_id=native.get("contact_point_id"),
                constrained_approach=bool(native.get("constrained")),
            )
        steps.append({"kind": "gripper", "pos": gripper_pos})
        if lift_dz > 0.0:
            seq = plan_pose_sequence(env, arm, self._move_steps(steps))
            lift_options: List[Tuple[str, List[float]]] = [
                ("vertical", [grasp_ee[0], grasp_ee[1], grasp_ee[2] + lift_dz] + list(grasp_ee[3:7]))
            ]
            shoulder = _arm_shoulder_xyz(env, arm)
            inward = np.array([shoulder[0] - grasp_ee[0], shoulder[1] - grasp_ee[1]])
            if np.linalg.norm(inward) > 1e-6:
                inward = inward / np.linalg.norm(inward) * 0.8 * lift_dz
                lift_options.append((
                    "inward_radial_relief",
                    [grasp_ee[0] + inward[0], grasp_ee[1] + inward[1], grasp_ee[2] + lift_dz] + list(grasp_ee[3:7]),
                ))
            chosen = lift_options[0]
            if seq["ok"]:
                for label, pose in lift_options:
                    if plan_pose_sequence(env, arm, [(pose, None)], start_qpos=seq["final_qpos"])["ok"]:
                        chosen = (label, pose)
                        break
            steps.append({"kind": "move", "pose": chosen[1], "constraint": None})
            meta["lift_mode"] = chosen[0]
            meta["lift_dz"] = lift_dz
        return {**args, _STEPS_KEY: steps, "_resolved": meta}, None

    def _resolve_place_steps(
        self, args: Dict[str, Any], arm: str, attempt: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        env = self.task_env
        oid = str(args.get("object_id", ""))
        if oid not in self.objects:
            attempt["stage"] = "tool_parameters"
            return None, f"Unknown object_id '{oid}'. Valid: {sorted(self.objects.keys())}"
        fp_id = args.get("functional_point_id", None)
        fp_id = int(fp_id) if fp_id is not None else None
        constrain = str(args.get("constrain", "auto"))
        pre_dis = float(args.get("pre_dis", 0.06))
        dis = float(args.get("dis", 0.0))
        pre_dis_axis = args.get("pre_dis_axis", "fp" if fp_id is not None else "grasp")
        is_open = bool(args.get("is_open", True))
        retreat = max(0.0, float(args.get("retreat_dis", 0.0) or 0.0)) if is_open else 0.0
        try:
            res = compute_safe_place_poses(
                env, self.objects, self.init_refs, oid, arm, args["target_pose"], constrain=constrain,
                functional_point_id=fp_id, pre_dis=pre_dis, dis=dis, pre_dis_axis=pre_dis_axis,
                retreat_dis=retreat, verify=True,
            )
        except (TypeError, ValueError, KeyError) as exc:
            attempt["stage"] = "tool_parameters"
            return None, str(exc)
        meta = {
            "placement_mode": res.get("mode"),
            "offset_deg": res.get("offset_deg"),
            "orientation_autocorrected": res.get("orientation_autocorrected"),
            "placed_object_pose_xyz_wxyz": res.get("object_pose"),
            "pre_functional_point_xyz": res.get("pre_functional_point_xyz"),
            "placed_functional_point_xyz": res.get("functional_point_xyz"),
            "effective_retreat_dis": res.get("effective_retreat_dis"),
            "retreat_fallback": bool(res.get("retreat_fallback", False)),
            "candidates_tested": res.get("candidates_tested"),
        }
        attempt["placement"] = meta
        if not res.get("feasible"):
            failed = str(res.get("failed_step") or "pre")
            idx = {"pre": 0, "final": 1, "retreat": 2}.get(failed, 0)
            pose = [res["pre_pose"], res["final_pose"], res.get("retreat_pose") or res["final_pose"]][idx]
            attempt["stage"] = "plan_path"
            attempt["failed_moves"] = [{
                "move_index": idx + 1,
                "target_xyz": [round(float(v), 4) for v in pose[:3]],
                "planner_status": res.get("planner_status"),
                "solver_status": res.get("solver_status"),
                "base_horizontal_distance_m": _base_horizontal_distance(env, arm, pose[:3]),
                "precheck": True,
            }]
            return None, f"place_object did not complete (plan_path): no IK-feasible placement among {res.get('candidates_tested')} orientations."
        steps: List[Dict[str, Any]] = [
            {"kind": "move", "pose": list(res["pre_pose"]), "constraint": None},
            {"kind": "move", "pose": list(res["final_pose"]), "constraint": None},
        ]
        if is_open:
            steps.append({"kind": "gripper", "pos": 1.0})
            if retreat > 0.0 and res.get("retreat_pose"):
                steps.append({"kind": "move", "pose": list(res["retreat_pose"]), "constraint": None})
        return {**args, _STEPS_KEY: steps, "_resolved": meta}, None

    def exec_primitive(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Atomically execute a native RoboTwin primitive with obstacle awareness; auto-rollback on ANY failure.

        Every move of the primitive is verified sequentially with cuRobo before physics is stepped, so
        planning failures cost no rollback. Grasps open first, are verified to hold the object (and to
        lift it when `lift_dz > 0`), and placements use the numerically safe, IK-swept solver.
        """
        if self.task_env is None:
            return {"ok": False, "error": "No active episode loaded."}
        args = {k: v for k, v in (args or {}).items() if not str(k).startswith("_")}
        if tool_name == "place_object":
            try:
                args = {**args, "target_pose": resolve_placement_target(self.objects, args)}
            except (TypeError, ValueError) as exc:
                return {"ok": False, "error": str(exc), "stack_depth": len(self.clean_stack)}

        t0 = time.perf_counter()
        rebuild_ms = self._ensure_clean_contact_state()
        env = self.task_env
        left_len_before = len(env.left_joint_path)
        right_len_before = len(env.right_joint_path)

        arm_str = str(args.get("arm", "")).lower()
        exempt_oids = self._compute_exempt_oids_for_tool(tool_name, args) if arm_str in ("left", "right") else set()
        injected_obstacles: List[str] = []
        used_obstacle_fallback = False
        if arm_str in ("left", "right") and tool_name != "set_gripper":
            injected_obstacles = self._sync_curobo_obstacles(arm_str, exempt_oids, table_only=False)

        env.plan_success = True
        env.need_plan = True
        env.save_data = False

        err_msg: Optional[str] = None
        ok = False
        stepped_physics = False
        diagnostics: List[Dict[str, Any]] = []
        exec_args: Dict[str, Any] = dict(args)
        extras: Dict[str, Any] = {}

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
                nonlocal stepped_physics, exec_args
                stepped_physics = False
                env_now = self.task_env
                obstacle_mode = "table_only" if used_obstacle_fallback or not injected_obstacles else "static_fixtures"
                attempt: Dict[str, Any] = {"obstacle_mode": obstacle_mode}
                diagnostics.append(attempt)
                if arm_str not in ("left", "right"):
                    attempt["stage"] = "tool_parameters"
                    return False, f"Invalid arm '{arm_str}'. Must be 'left' or 'right'."

                if tool_name == "grasp_object":
                    run_args, res_err = self._resolve_grasp_steps(args, arm_str, attempt)
                elif tool_name == "place_object":
                    run_args, res_err = self._resolve_place_steps(args, arm_str, attempt)
                else:
                    run_args, res_err = dict(args), None
                if res_err is not None or run_args is None:
                    attempt.setdefault("stage", "tool_parameters")
                    return False, res_err or f"{tool_name} could not be resolved."

                try:
                    act_tuple, build_err = build_primitive_action(env_now, self.objects, tool_name, run_args)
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

                # Verify the whole move sequence before any physics step (no rollback needed on failure).
                moves = [(list(a.target_pose), a.args.get("constraint_pose")) for a in act_tuple[1] if a.action == "move"]
                if moves:
                    seq = plan_pose_sequence(env_now, arm_str, moves)
                    if not seq["ok"]:
                        idx = int(seq["failed_step"] or 0)
                        xyz = moves[idx][0][:3]
                        attempt["stage"] = "plan_path"
                        attempt["failed_moves"] = [{
                            "move_index": idx + 1,
                            "target_xyz": [round(float(v), 4) for v in xyz],
                            "planner_status": seq.get("planner_status"),
                            "solver_status": seq.get("solver_status"),
                            "base_horizontal_distance_m": _base_horizontal_distance(env_now, arm_str, xyz),
                            "precheck": True,
                        }]
                        return False, f"{tool_name} did not complete (plan_path)."

                obj_z_before: Optional[float] = None
                if tool_name == "grasp_object":
                    obj_z_before = float(self.objects[str(args["object_id"])].wrapper.get_pose().p[2])

                failures: List[Dict[str, Any]] = []
                take_dense_action = env_now.take_dense_action

                def observe_dense_action(*a: Any, **kw: Any):
                    nonlocal stepped_physics
                    stepped_physics = True
                    return take_dense_action(*a, **kw)

                env_now.take_dense_action = observe_dense_action
                try:
                    with _observe_plan_path(env_now.robot, arm_str, failures):
                        res = env_now.move(act_tuple)
                finally:
                    env_now.take_dense_action = take_dense_action
                if not (res and env_now.plan_success):
                    attempt["stage"] = "plan_path" if failures else "execute_native_actions"
                    attempt["failed_moves"] = failures
                    return False, f"{tool_name} did not complete ({attempt['stage']})."

                if tool_name == "grasp_object":
                    oid = str(args["object_id"])
                    gs = grasp_status(env_now, self.objects, oid, arm_str)
                    lift_dz = max(0.0, float(args.get("lift_dz", 0.0) or 0.0))
                    extras.update(
                        grasp_contact=gs["grasp_contact"],
                        bilateral_grasp=gs["bilateral_grasp"],
                        grasped=gs["grasped"],
                        actual_opening_m=gs["actual_opening_m"],
                        grasp_relation=gs["relation"],
                        lift_delta_z_m=None,
                    )
                    if lift_dz > 0.0:
                        dz = float(self.objects[oid].wrapper.get_pose().p[2]) - float(obj_z_before or 0.0)
                        extras["lift_delta_z_m"] = round(dz, 4)
                        if not gs["grasped"] or dz < 0.4 * lift_dz:
                            attempt["stage"] = "verify_lift"
                            return False, (
                                f"The object did not follow the lift (object dz={dz:.3f} m for lift_dz={lift_dz:.3f} m, "
                                f"gripper relation: {gs['relation']})."
                            )
                    elif bool(args.get("verify_contact", True)) and not gs["grasped"]:
                        attempt["stage"] = "verify_grasp_contact"
                        if gs["relation"] == "no_contact":
                            return False, "The close completed with no contact between the requested object and gripper."
                        return False, (
                            f"The gripper did not pinch the object (relation: {gs['relation']}, opening "
                            f"{gs['actual_opening_m']:.4f} m, fingers in contact: {gs['finger_links_in_contact']})."
                        )
                exec_args = run_args
                return True, None

            ok, err_msg = _attempt_once()

            # Retry once in the table-only planner world if fixture proxies were injected.
            if (
                (not ok)
                and injected_obstacles
                and diagnostics[-1].get("stage") in (
                    "resolve_grasp_pose", "resolve_target_pose", "plan_path", "execute_native_actions",
                )
                and tool_name in ("grasp_object", "place_object", "move_to_pose", "move_by_displacement", "back_to_origin")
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
            physics_was_stepped = stepped_physics
            rb_ms = recover_failed_attempt()
            state = self.get_scene_state(include_image=True)
            return {
                "ok": False,
                "rolled_back": True,
                "physics_stepped": physics_was_stepped,
                "rollback_ms": round(rb_ms, 3),
                "elapsed_sec": round(elapsed, 3),
                "injected_obstacles": injected_obstacles,
                "obstacle_fallback": used_obstacle_fallback,
                "error": err_msg or "Unknown planning failure.",
                "planning_failure": diagnostics,
                **extras,
                **state,
            }

        # Success: cache exact planned joint paths and push onto pruned clean stack
        cached_left = deepcopy(self.task_env.left_joint_path[left_len_before:])
        cached_right = deepcopy(self.task_env.right_joint_path[right_len_before:])
        s_after = capture_snapshot(self.task_env, include_explicit_fallback=True)
        step_idx = len(self.clean_stack) + 1
        self.clean_stack.append(
            CleanActionEntry(
                step_idx=step_idx,
                tool_name=tool_name,
                args=deepcopy(exec_args),
                cached_left_paths=cached_left,
                cached_right_paths=cached_right,
                snapshot_after=s_after,
                elapsed_sec=elapsed,
            )
        )
        self.checkpoints.append(s_after)

        state = self.get_scene_state(include_image=True)
        out: Dict[str, Any] = {
            "ok": True,
            "rolled_back": False,
            "step_idx": step_idx,
            "elapsed_sec": round(elapsed, 3),
            "injected_obstacles": injected_obstacles,
            "obstacle_fallback": used_obstacle_fallback,
            "check_success": bool(state["scene_state"]["check_success"]),
            "settled_check_success": bool(state["scene_state"].get("settled_check_success", False)),
            "grippers_clear_of_objects": bool(state["scene_state"].get("grippers_clear_of_objects", False)),
        }
        if exec_args.get("_resolved"):
            out["resolved_plan"] = deepcopy(exec_args["_resolved"])
        if rebuild_ms:
            out["contact_state_rebuild_ms"] = round(rebuild_ms, 3)
        out.update(extras)
        out.update(state)
        return out

    def rollback(self, to_step: int) -> Dict[str, Any]:
        """Prune the branch and replay the surviving prefix from the takeover state."""
        if self.task_env is None or not self.checkpoints:
            return {"ok": False, "error": "No active episode checkpoints."}

        prev_depth = len(self.clean_stack)
        target = int(to_step)
        if target < 0 or target >= len(self.checkpoints):
            return {
                "ok": False,
                "error": f"Invalid to_step={target}. Valid checkpoint range: [0, {len(self.checkpoints) - 1}].",
            }

        if target != prev_depth:
            rb_ms = self._restore_clean_prefix(target)
        else:
            rb_ms = self._ensure_clean_contact_state()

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
                "args": {k: deepcopy(v) for k, v in e.args.items() if not str(k).startswith("_")},
                "elapsed_sec": round(e.elapsed_sec, 3),
            }
            for e in self.clean_stack
        ]
