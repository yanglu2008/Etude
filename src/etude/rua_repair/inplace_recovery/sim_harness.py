"""Task-agnostic privileged simulator harness with Trajectory Tree branching for In-Place Recovery.

Maintains server-side accepted tree nodes (node 0 = takeover state `t_now`) so
`checkout_node(node_id)` can restore the exact clean physics lineage `0 -> node_id`
for arbitrary branching and refinement without touching `sim_server.py`.
"""

from __future__ import annotations

import base64
import io
import json
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    _quat_wxyz_to_mat,
    capture_initial_object_refs,
    compute_geometry,
    compute_safe_place_poses,
    discover_scene_objects,
    get_object_details,
    get_scene_state_summary,
    grasp_status,
    native_grasp_plan,
    plan_pose_sequence,
    resolve_placement_target,
)

_STEPS_KEY = "_plan_steps"
POST_RELEASE_SETTLE_TICKS = 40


def needs_post_release_settle(tool_name: str, args: Dict[str, Any]) -> bool:
    """Return True for release actions whose objects need deterministic post-release settling."""
    if tool_name == "place_object" and bool(args.get("is_open", True)):
        return True
    if tool_name == "set_gripper" and float(args.get("target_pos", 1.0)) >= 0.5:
        return True
    return False


def step_post_release_settle(task_env: Any, ticks: int = POST_RELEASE_SETTLE_TICKS) -> None:
    """Deterministically settle physics after a release in BOTH Pass 1, lineage replay, and Pass 2.

    Holds current robot drive targets and gravity compensation for `ticks` (40 ticks = 0.16s at 250 Hz).
    When `task_env.save_data` is True (Pass 2 recording), captures frames at `save_freq` so recorded
    trajectories and videos stay temporally contiguous and 100% aligned with Pass 1 physics.
    """
    robot = task_env.robot
    entities = []
    for attr in ("left_entity", "right_entity"):
        ent = getattr(robot, attr, None)
        if ent is not None and all(ent is not e for e in entities):
            entities.append(ent)
    qf_fn = getattr(robot, "_entity_qf", None)
    save_data = bool(getattr(task_env, "save_data", False))
    save_freq = max(1, int(getattr(task_env, "save_freq", 15) or 15))
    n_ticks = max(0, int(ticks))
    for tick in range(n_ticks):
        if qf_fn is not None:
            for ent in entities:
                qf_fn(ent)
        task_env.scene.step()
        if save_data and ((tick + 1) % save_freq == 0):
            task_env._update_render()
            task_env._take_picture()
    task_env._update_render()
    if save_data and n_ticks > 0 and (n_ticks % save_freq != 0):
        task_env._take_picture()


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
    node_id: int
    step_idx: int
    tool_name: str
    args: Dict[str, Any]
    cached_left_paths: List[Any]
    cached_right_paths: List[Any]
    elapsed_sec: float = 0.0


def _capture_explicit_physx_state(task_env: Any) -> Dict[str, Any]:
    """Explicit per-actor & per-articulation PhysX state fallback."""
    import sapien.physx as px

    rigid_states: List[Tuple[Any, Any, np.ndarray, np.ndarray, bool]] = []
    for ent in task_env.scene.get_all_actors():
        for comp in ent.get_components():
            if isinstance(comp, px.PhysxRigidDynamicComponent):
                rigid_states.append((
                    comp,
                    ent.get_pose(),
                    np.array(comp.get_linear_velocity(), dtype=np.float64),
                    np.array(comp.get_angular_velocity(), dtype=np.float64),
                    bool(comp.is_sleeping() if callable(comp.is_sleeping) else comp.is_sleeping),
                ))

    art_states: List[Tuple[Any, Any, np.ndarray, np.ndarray, np.ndarray, List[Tuple[Any, float, float]]]] = []
    for art in task_env.scene.get_all_articulations():
        joint_drives = []
        for j in art.get_active_joints():
            dt = j.get_drive_target()
            dvt = j.get_drive_velocity_target()
            joint_drives.append((
                j,
                float(dt[0]) if hasattr(dt, "__len__") else float(dt),
                float(dvt[0]) if hasattr(dvt, "__len__") else float(dvt),
            ))
        art_states.append((
            art,
            art.get_root_pose(),
            np.array(art.get_qpos(), dtype=np.float64),
            np.array(art.get_qvel(), dtype=np.float64),
            np.array(art.get_qf(), dtype=np.float64),
            joint_drives,
        ))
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


def capture_snapshot(task_env: Any, include_explicit_fallback: bool = False) -> SimSnapshot:
    """Capture SAPIEN 3 PhysxCpuSystem.pack() + RoboTwin Python sidecar state."""
    t0 = time.perf_counter()
    physx_sys = _get_physx_system(task_env.scene)
    physx_bytes = physx_sys.pack() if (physx_sys is not None and hasattr(physx_sys, "pack")) else None

    robot_drives: List[Tuple[Any, float, float]] = []
    seen_art: set[int] = set()
    for art_attr in ("left_entity", "right_entity"):
        art = getattr(task_env.robot, art_attr, None)
        if art is not None and id(art) not in seen_art:
            seen_art.add(id(art))
            for j in art.get_active_joints():
                dt = j.get_drive_target()
                dvt = j.get_drive_velocity_target()
                robot_drives.append((
                    j,
                    float(dt[0]) if hasattr(dt, "__len__") else float(dt),
                    float(dvt[0]) if hasattr(dvt, "__len__") else float(dvt),
                ))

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
    need_explicit = include_explicit_fallback or (physx_bytes is None)
    explicit = _capture_explicit_physx_state(task_env) if need_explicit else {}
    return SimSnapshot(
        physx_bytes=physx_bytes,
        explicit_state=explicit,
        python_sidecar=sidecar,
        capture_ms=(time.perf_counter() - t0) * 1000.0,
    )


def restore_snapshot(task_env: Any, snap: SimSnapshot, force_explicit: bool = False) -> float:
    """Restore SAPIEN 3 PhysX + RoboTwin Python sidecar state."""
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
    """Rebuild native RoboTwin actions from a cached step list (identical in Pass 1 and Pass 2)."""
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
    """Translate a generic tool call into RoboTwin's native `(ArmTag, list[Action])` tuple."""
    from envs.utils import ArmTag

    arm_str = str(args.get("arm", "")).lower()
    if arm_str not in ("left", "right"):
        return None, f"Invalid arm '{arm_str}'. Must be 'left' or 'right'."
    arm = ArmTag(arm_str)

    if args.get(_STEPS_KEY):
        return (arm, _actions_from_steps(arm, args[_STEPS_KEY])), None

    if tool_name == "grasp_object":
        oid = str(args.get("object_id", ""))
        if oid not in objects:
            return None, f"Unknown object_id '{oid}'. Valid: {sorted(objects.keys())}"
        pre_grasp_pose = args.get("pre_grasp_pose_xyz_wxyz")
        grasp_pose = args.get("grasp_pose_xyz_wxyz")
        gripper_pos = float(args.get("gripper_pos", 0.0))
        if pre_grasp_pose is not None or grasp_pose is not None:
            if not all(
                isinstance(p, list) and len(p) == 7 and np.isfinite(np.asarray(p, dtype=float)).all()
                for p in (pre_grasp_pose, grasp_pose)
            ):
                return None, "Explicit grasp requires both finite 7-D world poses from a geometry candidate."
            actions = [
                *task_env.open_gripper(arm_tag=arm, pos=1.0)[1],
                *task_env.move_to_pose(arm_tag=arm, target_pose=[float(v) for v in pre_grasp_pose])[1],
                *task_env.move_to_pose(arm_tag=arm, target_pose=[float(v) for v in grasp_pose])[1],
                *task_env.close_gripper(arm_tag=arm, pos=gripper_pos)[1],
            ]
            return (arm, actions), None
        cp_id = args.get("contact_point_id")
        if cp_id is not None:
            cp_id = [int(x) for x in cp_id] if isinstance(cp_id, list) else int(cp_id)
        return task_env.grasp_actor(
            objects[oid].wrapper,
            arm_tag=arm,
            pre_grasp_dis=float(args.get("pre_grasp_dis", 0.06)),
            grasp_dis=float(args.get("grasp_dis", 0.0)),
            gripper_pos=gripper_pos,
            contact_point_id=cp_id,
        ), None

    if tool_name == "place_object":
        oid = str(args.get("object_id", ""))
        if oid not in objects:
            return None, f"Unknown object_id '{oid}'. Valid: {sorted(objects.keys())}"
        try:
            target_pose = resolve_placement_target(objects, args)
        except (TypeError, ValueError) as exc:
            return None, str(exc)
        fp_id = int(args["functional_point_id"]) if args.get("functional_point_id") is not None else None
        return task_env.place_actor(
            objects[oid].wrapper,
            arm_tag=arm,
            target_pose=target_pose,
            functional_point_id=fp_id,
            constrain=str(args.get("constrain", "auto")),
            pre_dis=float(args.get("pre_dis", 0.06)),
            dis=float(args.get("dis", 0.0)),
            pre_dis_axis=args.get("pre_dis_axis", "fp" if fp_id is not None else "grasp"),
            is_open=bool(args.get("is_open", True)),
        ), None

    if tool_name == "move_by_displacement":
        quat = args.get("quat")
        if quat is not None:
            quat = [float(v) for v in quat]
            if len(quat) != 4:
                return None, f"quat must have 4 elements [qw,qx,qy,qz], got {len(quat)}"
        return task_env.move_by_displacement(
            arm_tag=arm,
            x=float(args.get("dx", 0.0)),
            y=float(args.get("dy", 0.0)),
            z=float(args.get("dz", 0.0)),
            quat=quat,
            move_axis=str(args.get("move_axis", "world")),
        ), None

    if tool_name == "move_to_pose":
        raw_tp = args.get("target_pose")
        if not isinstance(raw_tp, (list, tuple)) or len(raw_tp) != 7:
            return None, "target_pose must have 7 elements [x,y,z,qw,qx,qy,qz]."
        return task_env.move_to_pose(arm_tag=arm, target_pose=[float(v) for v in raw_tp]), None

    if tool_name == "set_gripper":
        pos = float(np.clip(float(args.get("target_pos", 1.0)), 0.0, 1.0))
        return (task_env.open_gripper(arm_tag=arm, pos=pos) if pos >= 0.5 else task_env.close_gripper(arm_tag=arm, pos=pos)), None

    if tool_name == "back_to_origin":
        return task_env.back_to_origin(arm_tag=arm), None

    return None, f"Unsupported primitive tool '{tool_name}'."


@contextmanager
def _observe_plan_path(robot: Any, arm: str, failures: List[Dict[str, Any]]):
    """Capture RoboTwin's failed move and cuRobo solver status when exposed."""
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
    """Stateful simulator controller with Persistent Trajectory Tree branching & Pass-2 parity."""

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
        # Active lineage stack (kept in sync for sim_server /health and clean_recorder Pass 2)
        self.checkpoints: List[SimSnapshot] = []
        self.clean_stack: List[CleanActionEntry] = []
        # Persistent tree structures (node 0 = takeover state t_now)
        self.node_parents: Dict[int, Optional[int]] = {0: None}
        self.node_entries: Dict[int, CleanActionEntry] = {}
        self.node_errors: Dict[int, str] = {}
        self.active_node_id: int = 0
        self.next_node_id: int = 1
        self.use_explicit_fallback: bool = False
        self._contact_cache_dirty: bool = False
        self._settled_cache: Optional[Tuple[Any, Dict[str, Any]]] = None

    def _lineage(self, node_id: int) -> List[int]:
        nid: Optional[int] = int(node_id)
        path: List[int] = []
        seen: set[int] = set()
        while nid is not None and nid not in seen and nid in self.node_parents:
            seen.add(nid)
            path.append(nid)
            nid = self.node_parents[nid]
        return path[::-1]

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
    ) -> Dict[str, Any]:
        """Reset env to `seed`, silently replay `executed_actions[:t_start]`, and initialize node 0 (`t_now`)."""
        t0 = time.perf_counter()
        task_full_desc = _load_task_full_description(self.sim_root, task_name)
        setup_sec = self._ensure_env(task_name=task_name, seed=seed)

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

        self.task_env.need_plan = True
        self.task_env.save_data = False
        self.task_env.plan_success = True
        self.task_env.eval_success = False
        self.task_env.left_joint_path = []
        self.task_env.right_joint_path = []
        self.task_env.left_cnt = 0
        self.task_env.right_cnt = 0

        s0 = capture_snapshot(self.task_env, include_explicit_fallback=False)
        self.checkpoints = [s0]
        self.clean_stack = []
        self.node_parents = {0: None}
        self.node_entries = {}
        self.node_errors = {}
        self.active_node_id = 0
        self.next_node_id = 1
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
            "total_reset_sec": round(time.perf_counter() - t0, 3),
            "s0_capture_ms": round(s0.capture_ms, 3),
            "task_full_description": task_full_desc,
            **state,
        }

    def run_snapshot_smoke_test(self) -> Dict[str, Any]:
        """Verify PhysX pack/unpack restoration accuracy."""
        if self.task_env is None:
            return {"error": "No active episode loaded."}
        from envs.utils import ArmTag

        s_before = capture_snapshot(self.task_env, include_explicit_fallback=True)
        q_before = np.asarray(
            self.task_env.robot.get_left_arm_real_jointState() + self.task_env.robot.get_right_arm_real_jointState(),
            dtype=np.float64,
        )
        self.task_env.plan_success = True
        self.task_env.need_plan = True
        self.task_env.save_data = False
        if not self.task_env.move(self.task_env.move_by_displacement(arm_tag=ArmTag("right"), z=0.04)):
            self.task_env.plan_success = True
            self.task_env.move(self.task_env.open_gripper(arm_tag=ArmTag("right"), pos=0.5))

        unpack_ms = restore_snapshot(self.task_env, s_before, force_explicit=False)
        q_after = np.asarray(
            self.task_env.robot.get_left_arm_real_jointState() + self.task_env.robot.get_right_arm_real_jointState(),
            dtype=np.float64,
        )
        max_q_err = float(np.max(np.abs(q_after - q_before)))
        mode_used = "physx_pack_unpack"
        if max_q_err > 1e-5:
            self.use_explicit_fallback = True
            mode_used = "explicit_fallback"
            unpack_ms = restore_snapshot(self.task_env, s_before, force_explicit=True)
            q_after = np.asarray(
                self.task_env.robot.get_left_arm_real_jointState() + self.task_env.robot.get_right_arm_real_jointState(),
                dtype=np.float64,
            )
            max_q_err = float(np.max(np.abs(q_after - q_before)))

        self.task_env.left_joint_path = []
        self.task_env.right_joint_path = []
        self.task_env.left_cnt = 0
        self.task_env.right_cnt = 0
        self.task_env.plan_success = True
        self._contact_cache_dirty = True
        self._settled_cache = None
        return {
            "mode_used": mode_used,
            "pack_ms": round(s_before.capture_ms, 3),
            "unpack_ms": round(unpack_ms, 3),
            "max_qpos_err": max_q_err,
            "passed": max_q_err <= 1e-5,
        }

    def get_scene_state(self, include_image: bool = True) -> Dict[str, Any]:
        if self.task_env is None:
            return {"error": "No active episode loaded."}
        summary = get_scene_state_summary(self.task_env, self.objects, self.init_refs)
        settled = self.check_settled_success() if summary.get("check_success") else {"settled_check_success": False}
        summary["settled_check_success"] = bool(settled.get("settled_check_success", False))
        if settled.get("settle_diagnostics"):
            summary["settle_diagnostics"] = settled["settle_diagnostics"]
        out: Dict[str, Any] = {
            "active_node": self.active_node_id,
            "lineage": self._lineage(self.active_node_id),
            "stack_depth": len(self.clean_stack),
            "scene_state": summary,
        }
        if include_image:
            out["head_rgb_b64"] = _encode_jpeg_b64(capture_head_rgb(self.task_env))
        return out

    def check_settled_success(self, settle_steps: int = 60, force: bool = False) -> Dict[str, Any]:
        """Non-destructive physics stability check when raw check_success() is True."""
        if self.task_env is None:
            return {"settled_check_success": False}
        env = self.task_env
        raw = bool(env.check_success())
        if not raw and not force:
            return {"settled_check_success": False, "raw_check_success": False}
        key = (self.active_node_id, len(self.clean_stack))
        if self._settled_cache is not None and self._settled_cache[0] == key:
            return dict(self._settled_cache[1])

        import sapien.physx as px

        snap = capture_snapshot(env, include_explicit_fallback=self.use_explicit_fallback)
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
        self._settled_cache = (key, dict(result))
        return result

    def _ensure_clean_contact_state(self) -> float:
        """Rebuild the active lineage in a fresh scene if unpack left stale contact caches."""
        if not self._contact_cache_dirty or self.task_env is None:
            return 0.0
        ms = self._restore_clean_lineage(self._lineage(self.active_node_id))
        self._contact_cache_dirty = False
        return ms

    def get_object_details(self, object_id: str) -> Dict[str, Any]:
        if self.task_env is None:
            return {"error": "No active episode loaded."}
        return get_object_details(self.task_env, self.objects, object_id)

    def fresh_reset_to_t_start(self) -> float:
        """Create a brand-new PhysX scene via `setup_demo(seed) + silent_replay(t_start)`."""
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

    def _restore_clean_lineage(self, lineage_ids: Sequence[int]) -> float:
        """Rebuild an exact accepted lineage `[0, n1, ..., nk]` from cached cuRobo paths in a fresh scene."""
        started = time.perf_counter()
        entries = [self.node_entries[nid] for nid in lineage_ids[1:]]
        self.fresh_reset_to_t_start()
        env = self.task_env
        env.need_plan = False
        env.save_data = False
        env.left_joint_path = [deepcopy(path) for entry in entries for path in entry.cached_left_paths]
        env.right_joint_path = [deepcopy(path) for entry in entries for path in entry.cached_right_paths]
        env.left_cnt = env.right_cnt = 0
        try:
            for entry in entries:
                action, error = build_primitive_action(env, self.objects, entry.tool_name, entry.args)
                if error or action is None or not env.move(action) or not env.plan_success:
                    raise RuntimeError(f"Cannot reconstruct node {entry.node_id} ({entry.tool_name}): {error}")
                if needs_post_release_settle(entry.tool_name, entry.args):
                    step_post_release_settle(env)
            if env.left_cnt != len(env.left_joint_path) or env.right_cnt != len(env.right_joint_path):
                raise RuntimeError("Lineage reconstruction did not consume all cached planner paths.")
        finally:
            env.need_plan = True
        self.clean_stack = list(entries)
        self.active_node_id = int(lineage_ids[-1])
        self._contact_cache_dirty = False
        self._settled_cache = None
        return (time.perf_counter() - started) * 1000.0

    def checkout_node(self, node_id: Any, restore_physics: bool = True) -> Dict[str, Any]:
        """Checkout ANY prior accepted node `0 -> node_id` without deleting tree history."""
        if self.task_env is None:
            return {"ok": False, "error": "No active episode loaded."}
        if node_id is None or isinstance(node_id, bool):
            return {"ok": False, "invalid_args": True, "error": f"Invalid node_id={node_id!r}. Must be a non-negative integer."}
        try:
            target = int(node_id)
        except (TypeError, ValueError):
            return {"ok": False, "invalid_args": True, "error": f"Invalid node_id={node_id!r}. Must be an integer."}

        if target != 0 and target not in self.node_entries:
            accepted = [0] + sorted(self.node_entries.keys())
            if target in self.node_parents:
                parent_id = self.node_parents[target]
                err = self.node_errors.get(target, "action failed")
                return {
                    "ok": False,
                    "invalid_args": True,
                    "error": (
                        f"Node {target} failed ({err}) and has no accepted state. "
                        f"Checkout its parent node {parent_id} instead, or choose from accepted nodes {accepted}."
                    ),
                    "active_node": self.active_node_id,
                    "lineage": self._lineage(self.active_node_id),
                    "stack_depth": len(self.clean_stack),
                }
            return {
                "ok": False,
                "invalid_args": True,
                "error": f"Unknown node_id={target}. Accepted nodes: {accepted}.",
                "active_node": self.active_node_id,
                "lineage": self._lineage(self.active_node_id),
                "stack_depth": len(self.clean_stack),
            }

        prev_node = self.active_node_id
        line = self._lineage(target)
        if not restore_physics:
            self.active_node_id = target
            self.clean_stack = [self.node_entries[nid] for nid in line[1:]]
            self._contact_cache_dirty = True
            self._settled_cache = None
            return {
                "ok": True,
                "checked_out_node": target,
                "prev_node": prev_node,
                "active_node": target,
                "lineage": line,
                "stack_depth": len(self.clean_stack),
                "physics_restored": False,
            }

        already_here = target == prev_node
        rb_ms = self._ensure_clean_contact_state() if already_here else self._restore_clean_lineage(line)
        state = self.get_scene_state(include_image=True)
        return {
            "ok": True,
            "checked_out_node": target,
            "prev_node": prev_node,
            "already_at_node": already_here,
            "rollback_ms": round(rb_ms, 3),
            **state,
        }

    def rollback(self, to_step: int) -> Dict[str, Any]:
        """Backward-compatible wrapper: map active lineage depth `to_step` to `checkout_node`."""
        line = self._lineage(self.active_node_id)
        target_step = int(to_step)
        if target_step < 0 or target_step >= len(line):
            return {"ok": False, "error": f"Invalid to_step={target_step}. Valid range: [0, {len(line) - 1}]."}
        res = self.checkout_node(line[target_step], restore_physics=True)
        if res.get("ok"):
            res["rolled_back_to"] = target_step
            res["dropped_steps"] = (len(line) - 1) - target_step
        return res

    def compute_geometry(self, op: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run read-only geometry & IK in the same planner world as tool execution."""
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
        import transforms3d as t3d

        world_base = np.concatenate([
            np.asarray(planner.robot_origion_pose.p, dtype=np.float64),
            np.asarray(planner.robot_origion_pose.q, dtype=np.float64),
        ])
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

    def _sync_curobo_obstacles(self, arm_str: str, exempt_oids: set[str], table_only: bool = False) -> List[str]:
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
                    1.0, 0.0, 0.0, 0.0,
                ],
            }
        }
        injected: List[str] = []
        if not table_only:
            ee_pose = self.task_env.robot.get_left_ee_pose() if arm_str == "left" else self.task_env.robot.get_right_ee_pose()
            tcp_pose = self.task_env.robot.get_left_tcp_pose() if arm_str == "left" else self.task_env.robot.get_right_tcp_pose()
            ee_p = np.asarray(ee_pose[:3], dtype=np.float64)
            tcp_p = np.asarray(tcp_pose[:3], dtype=np.float64)

            for oid, obj in self.objects.items():
                if oid in exempt_oids:
                    continue
                obb = _compute_world_obb(obj)
                if obb is None:
                    continue
                bmin, bmax = obb["aabb_min"], obb["aabb_max"]
                if min(_aabb_min_distance(ee_p, ee_p, bmin, bmax), _aabb_min_distance(tcp_p, tcp_p, bmin, bmax)) < 0.07:
                    continue
                dims = np.maximum(bmax - bmin - 0.008, 0.015)
                cuboids[f"obs_{oid}"] = {
                    "dims": [float(v) for v in dims],
                    "pose": self._world_to_curobo_pose(planner, arm_str, 0.5 * (bmin + bmax)),
                }
                injected.append(oid)

        world_cfg = WorldConfig.from_dict({"cuboid": cuboids})
        try:
            planner.motion_gen.update_world(world_cfg)
            if getattr(planner, "motion_gen_batch", None) is not None:
                planner.motion_gen_batch.update_world(world_cfg)
        except Exception as exc:
            print(f"[SimHarness] WARNING: cuRobo update_world failed ({type(exc).__name__}: {exc})", flush=True)
            return []
        return injected

    def _compute_exempt_oids_for_tool(self, tool_name: str, args: Dict[str, Any]) -> set[str]:
        exempt: set[str] = set()
        target_oid = str(args["object_id"]) if args.get("object_id") else None
        if target_oid:
            exempt.add(target_oid)

        per_obj_contacts, _ = _extract_contacts_by_identity(self.task_env, self.objects)
        held = {oid for oid, c in per_obj_contacts.items() if c.get("left_gripper") or c.get("right_gripper")}
        exempt |= held
        for oid in list(held) + ([target_oid] if target_oid in per_obj_contacts else []):
            exempt.update(per_obj_contacts.get(oid, {}).get("other_objects", []))

        if tool_name in ("place_object", "move_to_pose") and args.get("target_pose"):
            tp = np.asarray(args["target_pose"][:3], dtype=np.float64)
            pts_check = [tp]
            if tool_name == "move_to_pose" and len(args["target_pose"]) >= 7:
                import transforms3d as t3d

                R = t3d.quaternions.quat2mat([float(v) for v in args["target_pose"][3:7]])
                pts_check.append(tp + R @ np.array([0.12, 0.0, 0.0]))
            for oid, obj in self.objects.items():
                obb = _compute_world_obb(obj)
                if obb is not None and any(_aabb_min_distance(pt, pt, obb["aabb_min"], obb["aabb_max"]) < 0.12 for pt in pts_check):
                    exempt.add(oid)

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

    def _compute_transit_exempt_oids(self, arm_str: str, pre_pose: Sequence[float], args: Dict[str, Any]) -> set[str]:
        """Obstacles exempted during Move 1 (cur_ee -> pre_pose): keep target fixture protected unless pre_pose enters it."""
        exempt: set[str] = set()
        if args.get("object_id"):
            exempt.add(str(args["object_id"]))
        per_obj_contacts, _ = _extract_contacts_by_identity(self.task_env, self.objects)
        held = {oid for oid, c in per_obj_contacts.items() if c.get("left_gripper") or c.get("right_gripper")}
        exempt |= held
        for oid in list(held):
            exempt.update(per_obj_contacts.get(oid, {}).get("other_objects", []))
        pre_p = np.asarray(pre_pose[:3], dtype=np.float64)
        for oid, obj in self.objects.items():
            if oid in exempt:
                continue
            obb = _compute_world_obb(obj)
            if obb is not None and _aabb_min_distance(pre_p, pre_p, obb["aabb_min"], obb["aabb_max"]) < 0.06:
                exempt.add(oid)
        return exempt

    @staticmethod
    def _move_steps(steps: Sequence[Dict[str, Any]]) -> List[Tuple[List[float], Optional[List[float]]]]:
        return [(list(s["pose"]), s.get("constraint")) for s in steps if s["kind"] == "move"]

    def _resolve_grasp_steps(
        self, args: Dict[str, Any], arm: str, attempt: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        env = self.task_env
        oid = str(args.get("object_id", ""))
        pre_grasp_dis = float(args.get("pre_grasp_dis", 0.06))
        grasp_dis = float(args.get("grasp_dis", 0.0))
        gripper_pos = float(np.clip(float(args.get("gripper_pos", 0.0)), 0.0, 1.0))
        lift_dz = max(0.0, float(args.get("lift_dz", 0.0) or 0.0))
        pre_pose = args.get("pre_grasp_pose_xyz_wxyz")
        grasp_pose = args.get("grasp_pose_xyz_wxyz")
        steps: List[Dict[str, Any]] = []
        meta: Dict[str, Any] = {}

        if pre_pose is not None or grasp_pose is not None:
            grasp_ee = [float(v) for v in grasp_pose]
            if abs(grasp_dis) > 1e-9:
                # Match native_grasp_plan sign: negative grasp_dis shifts deeper along EE approach axis (+R[:, 0]).
                R_g = _quat_wxyz_to_mat(grasp_ee[3:7])
                shift = -float(grasp_dis) * R_g[:, 0]
                grasp_ee = [round(grasp_ee[i] + float(shift[i]), 6) for i in range(3)] + grasp_ee[3:7]
                meta["grasp_dis_applied"] = round(float(grasp_dis), 5)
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
                    f"No feasible native contact-point grasp ({native.get('reason')}). "
                    "Call compute_geometry(op='propose_obb_grasps') and pass one candidate's poses."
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
        fp_id = int(args["functional_point_id"]) if args.get("functional_point_id") is not None else None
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
            if float(res.get("effective_retreat_dis") or 0.0) > 0.0 and res.get("retreat_pose"):
                steps.append({"kind": "move", "pose": list(res["retreat_pose"]), "constraint": None})
        return {**args, _STEPS_KEY: steps, "_resolved": meta}, None

    def _validate_basic_args(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Validate schema arguments before creating a tree node or invoking planners."""
        if tool_name not in ("grasp_object", "place_object", "move_by_displacement", "move_to_pose", "set_gripper", "back_to_origin"):
            return None, f"Unsupported primitive tool '{tool_name}'."
        arm_str = str(args.get("arm", "")).lower()
        if arm_str not in ("left", "right"):
            return None, f"Invalid arm '{arm_str}'. Must be 'left' or 'right'."
        clean = dict(args)
        clean["arm"] = arm_str
        if tool_name in ("grasp_object", "place_object"):
            oid = str(clean.get("object_id", ""))
            if oid not in self.objects:
                return None, f"Unknown object_id '{oid}'. Valid: {sorted(self.objects.keys())}"
        if tool_name == "grasp_object":
            pre_p, grp_p = clean.get("pre_grasp_pose_xyz_wxyz"), clean.get("grasp_pose_xyz_wxyz")
            if (pre_p is not None or grp_p is not None) and not all(
                isinstance(p, (list, tuple)) and len(p) == 7 and np.isfinite(np.asarray(p, dtype=float)).all()
                for p in (pre_p, grp_p)
            ):
                return None, "Explicit grasp requires both finite 7-D world poses from a geometry candidate."
        if tool_name == "place_object":
            try:
                clean["target_pose"] = resolve_placement_target(self.objects, clean)
            except (TypeError, ValueError) as exc:
                return None, str(exc)
        if tool_name == "move_to_pose":
            tp = clean.get("target_pose")
            if not isinstance(tp, (list, tuple)) or len(tp) != 7 or not np.isfinite(np.asarray(tp, dtype=float)).all():
                return None, "target_pose must be a finite 7-D list [x,y,z,qw,qx,qy,qz]."
        return clean, None

    def exec_primitive(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a native primitive (or `checkout_node`) and update the persistent Trajectory Tree."""
        if self.task_env is None:
            return {"ok": False, "error": "No active episode loaded."}
        raw_args = dict(args or {})

        # Tree navigation endpoint routed cleanly through sim_server /exec_tool
        if tool_name == "checkout_node":
            return self.checkout_node(
                node_id=raw_args.get("node_id"),
                restore_physics=bool(raw_args.get("restore_physics", True)),
            )

        clean_args = {k: v for k, v in raw_args.items() if not str(k).startswith("_")}
        validated_args, val_err = self._validate_basic_args(tool_name, clean_args)
        if val_err is not None or validated_args is None:
            return {
                "ok": False,
                "invalid_args": True,
                "error": val_err or "Invalid arguments.",
                "active_node": self.active_node_id,
                "lineage": self._lineage(self.active_node_id),
                "stack_depth": len(self.clean_stack),
            }

        t0 = time.perf_counter()
        rebuild_ms = self._ensure_clean_contact_state()
        env = self.task_env
        parent_id = self.active_node_id
        node_id = self.next_node_id
        self.next_node_id += 1
        self.node_parents[node_id] = parent_id

        left_len_before = len(env.left_joint_path)
        right_len_before = len(env.right_joint_path)
        arm_str = validated_args["arm"]
        exempt_oids = self._compute_exempt_oids_for_tool(tool_name, validated_args)
        injected_obstacles: List[str] = []
        synced_any_obstacles = False
        used_obstacle_fallback = False
        if tool_name != "set_gripper":
            injected_obstacles = self._sync_curobo_obstacles(arm_str, exempt_oids, table_only=False)
            synced_any_obstacles = bool(injected_obstacles)

        env.plan_success = True
        env.need_plan = True
        env.save_data = False

        err_msg: Optional[str] = None
        ok = False
        stepped_physics = False
        diagnostics: List[Dict[str, Any]] = []
        exec_args: Dict[str, Any] = dict(validated_args)
        extras: Dict[str, Any] = {}

        def recover_failed_attempt() -> float:
            if stepped_physics:
                return self._restore_clean_lineage(self._lineage(parent_id))
            started = time.perf_counter()
            self.task_env.left_joint_path = self.task_env.left_joint_path[:left_len_before]
            self.task_env.right_joint_path = self.task_env.right_joint_path[:right_len_before]
            self.task_env.plan_success = True
            return (time.perf_counter() - started) * 1000.0

        try:
            def _attempt_once() -> Tuple[bool, Optional[str]]:
                nonlocal stepped_physics, exec_args, synced_any_obstacles
                stepped_physics = False
                env_now = self.task_env
                attempt: Dict[str, Any] = {
                    "obstacle_mode": "table_only" if (used_obstacle_fallback or not injected_obstacles) else "scene_cuboids"
                }
                diagnostics.append(attempt)

                if tool_name == "grasp_object":
                    run_args, res_err = self._resolve_grasp_steps(validated_args, arm_str, attempt)
                elif tool_name == "place_object":
                    run_args, res_err = self._resolve_place_steps(validated_args, arm_str, attempt)
                else:
                    run_args, res_err = dict(validated_args), None
                if res_err is not None or run_args is None:
                    attempt.setdefault("stage", "resolve_steps")
                    return False, res_err or f"{tool_name} could not be resolved."

                act_tuple, build_err = build_primitive_action(env_now, self.objects, tool_name, run_args)
                if build_err is not None or act_tuple is None or not act_tuple[1]:
                    attempt["stage"] = "build_native_actions"
                    return False, build_err or f"{tool_name} returned no native actions."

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

                obj_z_before = (
                    float(self.objects[str(validated_args["object_id"])].wrapper.get_pose().p[2])
                    if tool_name == "grasp_object"
                    else None
                )
                failures: List[Dict[str, Any]] = []
                take_dense_action = env_now.take_dense_action

                def observe_dense_action(*a: Any, **kw: Any):
                    nonlocal stepped_physics
                    stepped_physics = True
                    return take_dense_action(*a, **kw)

                env_now.take_dense_action = observe_dense_action
                try:
                    with _observe_plan_path(env_now.robot, arm_str, failures):
                        # Fix D: For long-range place_object transit (cur_ee -> pre_pose > 12cm), protect
                        # target fixtures during Move 1 so cuRobo routes over/around instead of sweeping through them.
                        use_transit_split = (
                            tool_name == "place_object"
                            and (not used_obstacle_fallback)
                            and len(act_tuple[1]) >= 2
                            and act_tuple[1][0].action == "move"
                            and act_tuple[1][0].target_pose is not None
                        )
                        if use_transit_split:
                            cur_ee = (
                                env_now.robot.get_left_ee_pose()
                                if arm_str == "left"
                                else env_now.robot.get_right_ee_pose()
                            )
                            pre_p = act_tuple[1][0].target_pose
                            use_transit_split = float(np.linalg.norm(np.asarray(pre_p[:3]) - np.asarray(cur_ee[:3]))) > 0.12
                        if use_transit_split:
                            transit_exempt = self._compute_transit_exempt_oids(arm_str, act_tuple[1][0].target_pose, validated_args)
                            if self._sync_curobo_obstacles(arm_str, transit_exempt, table_only=False):
                                synced_any_obstacles = True
                            arm_tag = act_tuple[0]
                            res_m1 = env_now.move((arm_tag, [act_tuple[1][0]]))
                            if not (res_m1 and env_now.plan_success):
                                # Fall back cleanly to standard exempt_oids if transit cuboid is too tight
                                if not stepped_physics:
                                    env_now.left_joint_path = env_now.left_joint_path[:left_len_before]
                                    env_now.right_joint_path = env_now.right_joint_path[:right_len_before]
                                    env_now.plan_success = True
                                    failures.clear()
                                    self._sync_curobo_obstacles(arm_str, exempt_oids, table_only=False)
                                    res = env_now.move(act_tuple)
                                else:
                                    res = False
                            else:
                                self._sync_curobo_obstacles(arm_str, exempt_oids, table_only=False)
                                res = env_now.move((arm_tag, act_tuple[1][1:]))
                        else:
                            res = env_now.move(act_tuple)
                finally:
                    env_now.take_dense_action = take_dense_action

                if not (res and env_now.plan_success):
                    attempt["stage"] = "plan_path" if failures else "execute_native_actions"
                    attempt["failed_moves"] = failures
                    return False, f"{tool_name} did not complete ({attempt['stage']})."

                if needs_post_release_settle(tool_name, validated_args):
                    step_post_release_settle(env_now)

                if tool_name == "grasp_object":
                    oid = str(validated_args["object_id"])
                    gs = grasp_status(env_now, self.objects, oid, arm_str)
                    lift_dz = max(0.0, float(validated_args.get("lift_dz", 0.0) or 0.0))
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
                        min_lift = min(0.020, 0.30 * lift_dz)
                        if not gs["grasped"] or dz < min_lift:
                            attempt["stage"] = "verify_lift"
                            return False, (
                                f"Object did not follow lift (dz={dz:.3f}m < {min_lift:.3f}m for lift_dz={lift_dz:.3f}m, "
                                f"relation={gs['relation']})."
                            )
                    elif bool(validated_args.get("verify_contact", True)) and not gs["grasped"]:
                        attempt["stage"] = "verify_grasp_contact"
                        return False, (
                            f"Gripper did not secure object (relation={gs['relation']}, "
                            f"opening={gs['actual_opening_m']:.4f}m)."
                        )
                exec_args = run_args
                return True, None

            ok, err_msg = _attempt_once()
            if (
                (not ok)
                and synced_any_obstacles
                and diagnostics[-1].get("stage") in ("resolve_grasp_pose", "plan_path", "execute_native_actions")
                and tool_name in ("grasp_object", "place_object", "move_to_pose", "move_by_displacement", "back_to_origin")
            ):
                recover_failed_attempt()
                left_len_before = len(self.task_env.left_joint_path)
                right_len_before = len(self.task_env.right_joint_path)
                self._sync_curobo_obstacles(arm_str, set(), table_only=True)
                used_obstacle_fallback = True
                ok, err_msg = _attempt_once()
        except Exception as exc:
            err_msg = f"{tool_name} raised {type(exc).__name__}: {exc}"
        finally:
            if synced_any_obstacles:
                self._sync_curobo_obstacles(arm_str, set(), table_only=True)

        elapsed = time.perf_counter() - t0
        if ok:
            new_l = self.task_env.left_joint_path[left_len_before:]
            new_r = self.task_env.right_joint_path[right_len_before:]
            if any(isinstance(p, dict) and p.get("status") != "Success" for p in (*new_l, *new_r)):
                ok = False
                err_msg = f"{tool_name} produced a non-Success cached joint path entry."
        if not ok:
            physics_was_stepped = stepped_physics
            self.node_errors[node_id] = err_msg or "Planning failure."
            rb_ms = recover_failed_attempt()
            state = self.get_scene_state(include_image=True)
            return {
                "ok": False,
                "rolled_back": True,
                "node_id": node_id,
                "parent_id": parent_id,
                "physics_stepped": physics_was_stepped,
                "rollback_ms": round(rb_ms, 3),
                "elapsed_sec": round(elapsed, 3),
                "obstacle_fallback": used_obstacle_fallback,
                "error": self.node_errors[node_id],
                "planning_failure": diagnostics,
                **extras,
                **state,
            }

        # Accepted node: persist immutable CleanActionEntry in tree and advance active_node_id
        cached_left = deepcopy(self.task_env.left_joint_path[left_len_before:])
        cached_right = deepcopy(self.task_env.right_joint_path[right_len_before:])
        step_idx = len(self.clean_stack) + 1
        entry = CleanActionEntry(
            node_id=node_id,
            step_idx=step_idx,
            tool_name=tool_name,
            args=deepcopy(exec_args),
            cached_left_paths=cached_left,
            cached_right_paths=cached_right,
            elapsed_sec=elapsed,
        )
        self.node_entries[node_id] = entry
        self.clean_stack.append(entry)
        self.active_node_id = node_id
        self._settled_cache = None

        state = self.get_scene_state(include_image=True)
        out: Dict[str, Any] = {
            "ok": True,
            "rolled_back": False,
            "node_id": node_id,
            "parent_id": parent_id,
            "step_idx": step_idx,
            "elapsed_sec": round(elapsed, 3),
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

    def get_clean_tool_trace(self) -> List[Dict[str, Any]]:
        return [
            {
                "step_idx": idx,
                "node_id": e.node_id,
                "tool_name": e.tool_name,
                "args": {k: deepcopy(v) for k, v in e.args.items() if not str(k).startswith("_")},
                "elapsed_sec": round(e.elapsed_sec, 3),
            }
            for idx, e in enumerate(self.clean_stack, start=1)
        ]
