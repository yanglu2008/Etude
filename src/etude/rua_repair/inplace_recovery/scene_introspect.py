"""100% Task-Agnostic Privileged Scene Introspection and Generic 3D Geometry Utilities.

Discovers all interactive objects dynamically from `vars(task_env)` without any task-specific names,
reads real-time 6-DoF poses, world bboxes, contact/functional/target points + `model_data*.json`
semantic descriptions, physical contacts (by entity identity), live finger-joint gripper telemetry,
and provides exact, numerically safe 3D math helpers plus cuRobo-verified grasp / placement /
reorientation / handover / pull-closer proposals for objects in arbitrary post-failure poses.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import transforms3d as t3d

from etude.sim.scene_objects import DiscoveredObject, discover_scene_objects, extract_collision_parts

_WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
# RoboTwin contact-point frame -> gripper EE frame (x approach, y jaw), see Base_Task.get_grasp_pose.
_CONTACT_TO_GRASP = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
_EE_TO_TCP = 0.12  # RoboTwin universal EE->TCP offset along EE +x


def _quat_wxyz_to_mat(q: Sequence[float]) -> np.ndarray:
    return np.asarray(t3d.quaternions.quat2mat([float(v) for v in q]), dtype=np.float64)


def _mat_to_quat_wxyz(R: np.ndarray) -> List[float]:
    q = t3d.quaternions.mat2quat(np.asarray(R, dtype=np.float64))
    return [round(float(v), 6) for v in q]


def _pose_to_list(pose: Any) -> List[float]:
    if hasattr(pose, "p") and hasattr(pose, "q"):
        vals = list(pose.p) + list(pose.q)
    else:
        vals = list(pose)
    return [round(float(v), 5) for v in vals]


def _pose7_to_T(pose: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _quat_wxyz_to_mat(pose[3:7])
    T[:3, 3] = np.asarray(pose[:3], dtype=np.float64)
    return T


def _T_to_pose7(T: np.ndarray, digits: int = 5) -> List[float]:
    return [round(float(v), digits) for v in T[:3, 3]] + _mat_to_quat_wxyz(T[:3, :3])


def _unit(v: Any) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=np.float64).reshape(-1)[:3]
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-9:
        return None
    return v / n


def _rot_about(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    a = _unit(axis)
    if a is None or abs(float(angle_rad)) < 1e-12:
        return np.eye(3)
    return np.asarray(t3d.axangles.axangle2mat(a, float(angle_rad)), dtype=np.float64)


def _safe_align_matrix(v1: Any, v2: Any) -> np.ndarray:
    """Rotation taking direction v1 onto v2 (supports zero vectors, float drift and 180-degree flips)."""
    a, b = _unit(v1), _unit(v2)
    if a is None or b is None:
        return np.eye(3)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    if s < 1e-8:
        if c > 0.0:
            return np.eye(3)
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        return _rot_about(np.cross(a, helper), np.pi)
    return _rot_about(axis / s, float(np.arctan2(s, c)))


def _project_to_plane(v: np.ndarray, x_ax: np.ndarray, y_ax: np.ndarray) -> np.ndarray:
    return float(np.dot(v, x_ax)) * x_ax + float(np.dot(v, y_ax)) * y_ax


def resolve_placement_target(objects: Dict[str, DiscoveredObject], args: Dict[str, Any]) -> List[float]:
    """Resolve the world pose of a named destination point, or accept an explicit pose."""
    raw_pose = args.get("target_pose")
    if raw_pose is not None:
        pose = [float(v) for v in raw_pose]
        if len(pose) == 3:
            pose += [1.0, 0.0, 0.0, 0.0]
    else:
        object_id = args.get("target_object_id")
        if object_id not in objects or args.get("target_functional_point_id") is None:
            raise ValueError("Supply target_pose or a valid target_object_id with target_functional_point_id")
        index = int(args["target_functional_point_id"])
        wrapper = objects[object_id].wrapper
        if index < 0 or not hasattr(wrapper, "get_functional_point"):
            raise ValueError(f"Invalid destination functional point {index} on {object_id}")
        point = wrapper.get_functional_point(index, "list")
        if point is None:
            raise ValueError(f"No destination functional point {index} on {object_id}")
        pose = [float(v) for v in point]
    if len(pose) != 7 or not np.isfinite(pose).all():
        raise ValueError("Placement target must contain finite xyz and wxyz orientation")
    q = np.asarray(pose[3:7], dtype=np.float64)
    qn = float(np.linalg.norm(q))
    if qn < 1e-6:
        raise ValueError("Placement target quaternion must be non-zero")
    return pose[:3] + [float(v) for v in (q / qn)]


def capture_initial_object_refs(objects: Dict[str, DiscoveredObject]) -> Dict[str, Dict[str, Any]]:
    """Record step-0 poses and dominant vertical axes for task-agnostic up_z & displacement metrics."""
    refs: Dict[str, Dict[str, Any]] = {}
    for oid, obj in objects.items():
        pose = obj.wrapper.get_pose()
        p0 = np.asarray(pose.p, dtype=np.float64)
        R0 = _quat_wxyz_to_mat(pose.q)
        r0_z = R0[2, :]
        up_axis = int(np.argmax(np.abs(r0_z)))
        up_sign = float(np.sign(r0_z[up_axis])) if r0_z[up_axis] != 0.0 else 1.0
        refs[oid] = {"p0": p0, "up_axis": up_axis, "up_sign": up_sign}
    return refs


def _up_local(init_refs: Optional[Dict[str, Dict[str, Any]]], oid: str) -> Optional[np.ndarray]:
    """Object-local axis that pointed up at episode start (task-agnostic 'upright' definition)."""
    if not init_refs or oid not in init_refs:
        return None
    ref = init_refs[oid]
    v = np.zeros(3)
    v[int(ref["up_axis"])] = float(ref.get("up_sign", 1.0)) or 1.0
    return v


# ----------------------------------------------------------------------------------------------
# Object geometry
# ----------------------------------------------------------------------------------------------


def _object_local_box(obj: DiscoveredObject) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return (center_local, half_extents_local) of an object's metadata bounding box (scaled)."""
    cfg = getattr(obj.wrapper, "config", None) or {}
    extents = cfg.get("extents")
    if extents is None:
        return None
    ext_arr = np.asarray(extents, dtype=np.float64)
    sc_arr = np.asarray(cfg.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    if sc_arr.ndim == 0:
        sc_arr = np.full(3, float(sc_arr))
    if obj.model_name == "box" and np.allclose(ext_arr, sc_arr):
        half_ext = ext_arr
    else:
        half_ext = (ext_arr * sc_arr) / 2.0
    center_local = np.asarray(cfg.get("center", [0.0, 0.0, 0.0]), dtype=np.float64) * sc_arr
    return center_local, half_ext


def _obb_dict(center: np.ndarray, R: np.ndarray, half_ext: np.ndarray) -> Dict[str, Any]:
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    corners_world = (R @ (corners * half_ext).T).T + center
    bmin = corners_world.min(axis=0)
    bmax = corners_world.max(axis=0)
    return {
        "center_world": center,
        "axes_world": R,  # columns are OBB unit axes in world frame
        "half_extents": half_ext,
        "full_extents": 2.0 * half_ext,
        "aabb_min": bmin,
        "aabb_max": bmax,
        "aabb_size": bmax - bmin,
    }


def _compute_world_obb(obj: DiscoveredObject) -> Optional[Dict[str, Any]]:
    """Compute exact real-time world-frame Oriented Bounding Box (OBB) and AABB for any RoboTwin actor.

    Uses asset metadata extents when present, otherwise falls back to the live PhysX collision shapes.
    """
    pose = obj.wrapper.get_pose()
    T = pose.to_transformation_matrix()
    R = np.asarray(T[:3, :3], dtype=np.float64)
    t = np.asarray(T[:3, 3], dtype=np.float64)
    box = _object_local_box(obj)
    if box is not None:
        center_local, half_ext = box
        return _obb_dict(R @ center_local + t, R, half_ext)
    try:
        parts = extract_collision_parts(obj)
    except Exception:
        parts = []
    if not parts:
        return None
    verts = np.concatenate([p["vertices_world"] for p in parts], axis=0)
    local = (verts - t) @ R
    lo, hi = local.min(axis=0), local.max(axis=0)
    return _obb_dict(R @ ((lo + hi) / 2.0) + t, R, (hi - lo) / 2.0)


def _compute_world_bbox(obj: DiscoveredObject) -> Optional[Dict[str, Any]]:
    obb = _compute_world_obb(obj)
    if obb is None:
        return None
    return {
        "min": [round(float(v), 4) for v in obb["aabb_min"]],
        "max": [round(float(v), 4) for v in obb["aabb_max"]],
        "size": [round(float(v), 4) for v in obb["aabb_size"]],
    }


def _tabletop_bounds(task_env: Any) -> Optional[Dict[str, Any]]:
    """Read the tabletop collision box from the live simulator support geometry."""
    from sapien.physx import PhysxCollisionShapeBox

    table = getattr(task_env, "table", None)
    if table is None:
        return None
    table = getattr(table, "actor", table)
    boxes = [
        shape for component in table.get_components()
        for shape in getattr(component, "collision_shapes", ())
        if isinstance(shape, PhysxCollisionShapeBox)
    ]
    if not boxes:
        return None
    top = max(boxes, key=lambda shape: float(np.prod(shape.half_size[:2])))
    pose = table.get_pose() * top.local_pose
    extent = np.abs(_quat_wxyz_to_mat(pose.q)) @ np.asarray(top.half_size)
    low = pose.p - extent
    high = pose.p + extent
    return {
        "min_xy": [round(float(v), 4) for v in low[:2]],
        "max_xy": [round(float(v), 4) for v in high[:2]],
        "surface_z": round(float(high[2]), 4),
    }


def _table_z(task_env: Any) -> float:
    try:
        tb = _tabletop_bounds(task_env)
    except Exception:
        tb = None
    if tb:
        return float(tb["surface_z"])
    return 0.74 + float(getattr(task_env, "table_z_bias", 0.0))


def _aabb_min_distance(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> float:
    """Euclidean distance between two axis-aligned bounding boxes (0.0 if overlapping)."""
    gap = np.maximum(0.0, np.maximum(min_a - max_b, min_b - max_a))
    return float(np.linalg.norm(gap))


def _point_in_inflated_aabb(pt: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, margin: float = 0.025) -> bool:
    return bool(np.all(pt >= (bmin - margin)) and np.all(pt <= (bmax + margin)))


def _make_ee_frame(approach_dir: np.ndarray, jaw_hint: np.ndarray) -> Optional[np.ndarray]:
    """Build orthonormal EE rotation matrix R=[x_approach, y_jaw, z_ortho] with natural upward z_ee preference."""
    x_ax = np.asarray(approach_dir, dtype=np.float64)
    nx = float(np.linalg.norm(x_ax))
    if nx < 1e-8:
        return None
    x_ax = x_ax / nx

    y_raw = np.asarray(jaw_hint, dtype=np.float64)
    y_raw = y_raw - np.dot(y_raw, x_ax) * x_ax
    ny = float(np.linalg.norm(y_raw))
    if ny < 1e-6:
        # Fallback orthogonal vector
        alt = np.array([0.0, 1.0, 0.0]) if abs(x_ax[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        y_raw = alt - np.dot(alt, x_ax) * x_ax
        ny = float(np.linalg.norm(y_raw))
        if ny < 1e-6:
            return None
    y_ax = y_raw / ny
    z_ax = np.cross(x_ax, y_ax)
    # Parallel-jaw gripper is symmetric under 180-deg roll around x_ax; keep z_ax pointing toward +z / +y naturally
    if z_ax[2] < -0.15 or (abs(z_ax[2]) <= 0.15 and z_ax[1] < 0.0):
        y_ax = -y_ax
        z_ax = -z_ax
    return np.column_stack([x_ax, y_ax, z_ax])


# ----------------------------------------------------------------------------------------------
# Robot kinematics helpers (cuRobo planning through RoboTwin's robot wrappers)
# ----------------------------------------------------------------------------------------------


def _rotate_num() -> int:
    try:
        from envs._GLOBAL_CONFIGS import ROTATE_NUM

        return int(ROTATE_NUM)
    except Exception:
        return 10


def _arm_entity(task_env: Any, arm: str) -> Any:
    return task_env.robot.left_entity if arm == "left" else task_env.robot.right_entity


def _qpos_after(task_env: Any, arm: str, base_qpos: np.ndarray, arm_positions: Sequence[float]) -> np.ndarray:
    """Full articulation qpos with the planned arm joints replaced (for sequential planning).

    Kept as float32 (the dtype SAPIEN returns): cuRobo builds its start-state tensor from these values.
    """
    q = np.array(base_qpos, dtype=np.float32).copy()
    planner = getattr(task_env.robot, f"{arm}_planner", None)
    all_joints = list(getattr(planner, "all_joints", []) or [])
    names = list(getattr(planner, "active_joints_name", []) or [])
    if not all_joints or not names:
        entity = _arm_entity(task_env, arm)
        active = entity.get_active_joints()
        joints = task_env.robot.left_arm_joints if arm == "left" else task_env.robot.right_arm_joints
        for k, joint in enumerate(joints):
            if k < len(arm_positions) and joint in active:
                q[active.index(joint)] = float(arm_positions[k])
        return q
    for k, name in enumerate(names):
        if name in all_joints and k < len(arm_positions):
            q[all_joints.index(name)] = float(arm_positions[k])
    return q


@contextmanager
def _capture_solver_status(task_env: Any, arm: str, sink: Dict[str, Any]) -> Iterator[None]:
    """Record the cuRobo MotionGen status name of the most recent plan_single call."""
    planner = getattr(task_env.robot, f"{arm}_planner", None)
    motion_gen = getattr(planner, "motion_gen", None)
    original = getattr(motion_gen, "plan_single", None)
    if original is None:
        yield
        return

    def observed(*args: Any, **kwargs: Any):
        result = original(*args, **kwargs)
        status = getattr(result, "status", None)
        sink["solver_status"] = getattr(status, "name", None) or (str(status) if status is not None else None)
        return result

    motion_gen.plan_single = observed
    try:
        yield
    finally:
        motion_gen.plan_single = original


def plan_pose_sequence(
    task_env: Any,
    arm: str,
    steps: Sequence[Tuple[Sequence[float], Optional[Sequence[float]]]],
    start_qpos: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Sequentially verify EE goal poses with cuRobo, chaining each plan's final joints into the next.

    `steps` is a list of `(pose7, constraint_pose_or_None)`. Nothing is executed in physics.
    """
    entity = _arm_entity(task_env, arm)
    q = np.asarray(entity.get_qpos(), dtype=np.float32) if start_qpos is None else np.asarray(start_qpos, dtype=np.float32)
    out: Dict[str, Any] = {"ok": True, "failed_step": None, "planner_status": None, "solver_status": None, "waypoints": []}
    for i, (pose, constraint) in enumerate(steps):
        plan_fn = getattr(task_env.robot, f"{arm}_plan_path")
        sink: Dict[str, Any] = {}
        try:
            with _capture_solver_status(task_env, arm, sink):
                res = plan_fn([float(v) for v in pose], constraint_pose=constraint, last_qpos=q)
        except Exception as exc:  # planner exceptions must never crash read-only tools
            res = {"status": f"Exception: {type(exc).__name__}: {exc}"}
        status = res.get("status") if isinstance(res, dict) else None
        if status != "Success":
            out.update(ok=False, failed_step=i, planner_status=str(status), solver_status=sink.get("solver_status"))
            out["failed_target_xyz"] = [round(float(v), 4) for v in pose[:3]]
            break
        pos = np.asarray(res.get("position", []))
        out["waypoints"].append(int(len(pos)))
        if len(pos):
            q = _qpos_after(task_env, arm, q, pos[-1])
    out["final_qpos"] = q
    return out


def _plan_batch_pre(task_env: Any, arm: str, poses: List[List[float]]) -> List[Optional[np.ndarray]]:
    """Batch-check many EE poses from the current joints; returns final full qpos (or None) per pose."""
    n_batch = _rotate_num()
    plan_multi = getattr(task_env.robot, f"{arm}_plan_multi_path")
    entity = _arm_entity(task_env, arm)
    base_q = np.asarray(entity.get_qpos(), dtype=np.float32)
    results: List[Optional[np.ndarray]] = [None] * len(poses)
    for start in range(0, len(poses), n_batch):
        chunk = poses[start : start + n_batch]
        if len(chunk) == 1:
            seq = plan_pose_sequence(task_env, arm, [(chunk[0], None)])
            results[start] = seq["final_qpos"] if seq["ok"] else None
            continue
        padded = list(chunk) + [chunk[0]] * (n_batch - len(chunk))
        try:
            res = plan_multi(padded)
        except Exception:
            res = {"status": []}
        statuses = list(res.get("status", [])) if isinstance(res, dict) else []
        positions = res.get("position") if isinstance(res, dict) else None
        for j in range(len(chunk)):
            if j < len(statuses) and str(statuses[j]) == "Success":
                final = None
                try:
                    final = np.asarray(positions[j])[-1]
                except Exception:
                    final = None
                results[start + j] = _qpos_after(task_env, arm, base_q, final) if final is not None else base_q.copy()
    return results


def _arm_shoulder_xyz(task_env: Any, arm: str) -> np.ndarray:
    joints = task_env.robot.left_arm_joints if arm == "left" else task_env.robot.right_arm_joints
    try:
        return np.asarray(joints[0].get_global_pose().p, dtype=np.float64)
    except Exception:
        planner = getattr(task_env.robot, f"{arm}_planner", None)
        base = getattr(planner, "robot_origion_pose", None)
        return np.asarray(base.p, dtype=np.float64) if base is not None else np.zeros(3)


def _base_horizontal_distance(task_env: Any, arm: str, xyz: Sequence[float]) -> Optional[float]:
    planner = getattr(task_env.robot, f"{arm}_planner", None)
    base = getattr(planner, "robot_origion_pose", None)
    if base is None:
        return None
    return round(float(np.linalg.norm(np.asarray(xyz, dtype=np.float64)[:2] - np.asarray(base.p)[:2])), 4)


# ----------------------------------------------------------------------------------------------
# Contacts and live gripper telemetry
# ----------------------------------------------------------------------------------------------


def _finger_link_names(robot: Any, arm: str) -> set:
    names = set(getattr(robot, f"{arm}_fix_gripper_name", []) or [])
    for g in getattr(robot, f"{arm}_gripper", []) or []:
        try:
            names.add(g[0].child_link.get_name())
        except Exception:
            pass
    return names


def gripper_telemetry(task_env: Any, arm: str) -> Dict[str, Any]:
    """Commanded vs actual finger opening read from the live finger joint positions."""
    robot = task_env.robot
    commanded = float(robot.get_left_gripper_val() if arm == "left" else robot.get_right_gripper_val())
    out: Dict[str, Any] = {"commanded_val": round(commanded, 4)}
    joints = getattr(robot, f"{arm}_gripper", None) or []
    scale = getattr(robot, f"{arm}_gripper_scale", None)
    try:
        entity = _arm_entity(task_env, arm)
        qpos = np.asarray(entity.get_qpos(), dtype=np.float64)
        active = entity.get_active_joints()
        values = []
        for joint, mult, off in joints:
            values.append((float(qpos[active.index(joint)]), float(mult), float(off)))
        if values and scale is not None:
            lo, hi = float(scale[0]), float(scale[1])
            q0, m0, o0 = values[0]
            base_q = (q0 - o0) / m0 if abs(m0) > 1e-9 else q0
            out["actual_opening_norm"] = round(float(np.clip((base_q - lo) / max(hi - lo, 1e-9), 0.0, 1.0)), 4)
            out["actual_opening_m"] = round(float(sum(max(q, 0.0) for q, _, _ in values)), 5)
            out["max_jaw_width_m"] = round(float(sum(max(hi * m + o, 0.0) for _, m, o in values)), 4)
    except Exception:
        pass
    out.setdefault("max_jaw_width_m", 0.08)
    return out


def _extract_contacts_by_identity(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Query `scene.get_contacts()` using entity object identity (safe even when entity names collide).

    Besides the boolean `left_gripper` / `right_gripper` flags, each object reports which individual
    finger links touch it (`left_finger_links`, `right_finger_links`), so a bilateral pinch can be told
    apart from a single-finger graze.
    """
    robot = task_env.robot
    left_finger_names = _finger_link_names(robot, "left")
    right_finger_names = _finger_link_names(robot, "right")

    ent_to_oid: Dict[int, str] = {}
    for oid, obj in objects.items():
        for eid in obj.entity_ids:
            ent_to_oid[eid] = oid

    per_obj: Dict[str, Dict[str, Any]] = {
        oid: {
            "left_gripper": False,
            "right_gripper": False,
            "table": False,
            "other_objects": set(),
            "left_finger_links": set(),
            "right_finger_links": set(),
        }
        for oid in objects
    }
    pair_labels: set[str] = set()

    for contact in task_env.scene.get_contacts():
        if len(contact.points) == 0:
            continue
        e0 = contact.bodies[0].entity
        e1 = contact.bodies[1].entity
        id0, id1 = id(e0), id(e1)
        n0, n1 = str(e0.name), str(e1.name)
        o0 = ent_to_oid.get(id0)
        o1 = ent_to_oid.get(id1)

        for self_oid, p_name, p_oid in ((o0, n1, o1), (o1, n0, o0)):
            if self_oid is None:
                continue
            if p_name in left_finger_names:
                per_obj[self_oid]["left_gripper"] = True
                per_obj[self_oid]["left_finger_links"].add(p_name)
                pair_labels.add(f"{self_oid} <-> left_gripper")
            elif p_name in right_finger_names:
                per_obj[self_oid]["right_gripper"] = True
                per_obj[self_oid]["right_finger_links"].add(p_name)
                pair_labels.add(f"{self_oid} <-> right_gripper")
            elif p_name == "table":
                per_obj[self_oid]["table"] = True
                pair_labels.add(f"{self_oid} <-> table")
            elif p_oid is not None and p_oid != self_oid:
                per_obj[self_oid]["other_objects"].add(p_oid)
                a, b = sorted((self_oid, p_oid))
                pair_labels.add(f"{a} <-> {b}")

    for oid in per_obj:
        for key in ("other_objects", "left_finger_links", "right_finger_links"):
            per_obj[oid][key] = sorted(per_obj[oid][key])
    return per_obj, sorted(pair_labels)


def grasp_status(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
    arm: str,
    contacts: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Classify the gripper/object relation: none, touch, single-finger graze, or a real grasp."""
    if contacts is None:
        contacts, _ = _extract_contacts_by_identity(task_env, objects)
    tel = gripper_telemetry(task_env, arm)
    c = contacts.get(object_id, {})
    fingers = list(c.get(f"{arm}_finger_links", []))
    touching = bool(c.get(f"{arm}_gripper", False))
    commanded = float(tel.get("commanded_val", 1.0))
    has_opening = tel.get("actual_opening_m") is not None
    opening = float(tel.get("actual_opening_m", 0.0) or 0.0)
    bilateral = len(fingers) >= 2
    closing = commanded < 0.5
    empty_closed = bool(has_opening and commanded <= 0.15 and opening < 0.0012)
    grasped = bool(touching and closing and not empty_closed and (bilateral or opening >= 0.0015))
    if not touching:
        relation = "no_contact"
    elif not closing:
        relation = "open_gripper_touch"
    elif grasped:
        relation = "grasped"
    elif empty_closed and bilateral:
        relation = "closed_empty_outer_touch"
    else:
        relation = "closed_empty_single_finger_graze"
    return {
        "grasp_contact": touching,
        "bilateral_grasp": bool(bilateral and touching),
        "grasped": grasped,
        "finger_links_in_contact": fingers,
        "actual_opening_m": round(opening, 5),
        "relation": relation,
    }


def _get_descriptions(cfg: Dict[str, Any], candidates: Sequence[str]) -> List[str]:
    for key in candidates:
        val = cfg.get(key)
        if isinstance(val, list):
            return [str(x) for x in val]
    return []


def _count_points(wrapper: Any, ptype: str) -> int:
    cfg = getattr(wrapper, "config", None)
    points_map = getattr(wrapper, "POINTS", None)
    if not isinstance(cfg, dict) or not isinstance(points_map, dict):
        return 0
    key = points_map.get(ptype)
    arr = cfg.get(key) if key else None
    return len(arr) if isinstance(arr, list) else 0


def _is_dynamic_object(obj: DiscoveredObject) -> bool:
    """Return True iff the object has a non-kinematic positive-mass dynamic rigid body or articulation."""
    import sapien.physx as px

    if obj.actor_type == "ArticulationActor":
        return True
    ent = getattr(obj.wrapper, "actor", obj.wrapper)
    if not hasattr(ent, "get_components"):
        return True
    has_rigid = False
    for comp in ent.get_components():
        if isinstance(comp, px.PhysxRigidDynamicComponent):
            has_rigid = True
            is_kin = bool(comp.kinematic() if callable(comp.kinematic) else comp.kinematic)
            mass = float(comp.mass() if callable(comp.mass) else comp.mass)
            if (not is_kin) and mass > 0.0:
                return True
        elif isinstance(comp, px.PhysxRigidStaticComponent):
            has_rigid = True
    return not has_rigid


def get_scene_state_summary(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    init_refs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a compact, 100% task-agnostic privileged state summary for the VLM Agent."""
    per_obj_contacts, contact_pairs = _extract_contacts_by_identity(task_env, objects)
    robot = task_env.robot

    obj_summaries: Dict[str, Any] = {}
    for oid, obj in objects.items():
        pose = obj.wrapper.get_pose()
        p = np.asarray(pose.p, dtype=np.float64)
        R = _quat_wxyz_to_mat(pose.q)
        rpy_deg = [round(float(np.degrees(a)), 1) for a in t3d.euler.mat2euler(R, "sxyz")]

        up_z = None
        dxyz = None
        if init_refs and oid in init_refs:
            ref = init_refs[oid]
            up_z = round(float(R[2, ref["up_axis"]] * ref["up_sign"]), 4)
            dxyz = round(float(np.linalg.norm(p - ref["p0"])), 4)

        entry: Dict[str, Any] = {
            "object_id": oid,
            "model_name": obj.model_name,
            "actor_type": obj.actor_type,
            "is_dynamic": _is_dynamic_object(obj),
            "pose_xyz_wxyz": _pose_to_list(pose),
            "rpy_deg": rpy_deg,
            "up_z_vs_init": up_z,
            "delta_xyz_from_init": dxyz,
            "bbox_world": _compute_world_bbox(obj),
            "num_contact_points": _count_points(obj.wrapper, "contact"),
            "num_functional_points": _count_points(obj.wrapper, "functional"),
            "num_target_points": _count_points(obj.wrapper, "target"),
            "contacts": per_obj_contacts.get(oid, {}),
        }
        if obj.actor_type == "ArticulationActor":
            entry["qpos"] = [round(float(v), 4) for v in obj.wrapper.get_qpos()]
            entry["qlimits"] = [[round(float(x), 4) for x in lim] for lim in obj.wrapper.get_qlimits()]
        if obj.solid_color_rgb is not None:
            entry["solid_color_rgb"] = list(obj.solid_color_rgb)
        obj_summaries[oid] = entry

    tabletop = _tabletop_bounds(task_env)
    table_z = tabletop["surface_z"] if tabletop else round(0.74 + float(getattr(task_env, "table_z_bias", 0.0)), 4)

    robot_summary: Dict[str, Any] = {}
    any_gripper_contact = False
    for arm in ("left", "right"):
        tel = gripper_telemetry(task_env, arm)
        grasped_objects: List[str] = []
        finger_contacts: Dict[str, int] = {}
        for oid in objects:
            st = grasp_status(task_env, objects, oid, arm, contacts=per_obj_contacts)
            if st["grasp_contact"]:
                any_gripper_contact = True
                finger_contacts[oid] = len(st["finger_links_in_contact"])
            if st["grasped"]:
                grasped_objects.append(oid)
        ee = robot.get_left_ee_pose() if arm == "left" else robot.get_right_ee_pose()
        tcp = robot.get_left_tcp_pose() if arm == "left" else robot.get_right_tcp_pose()
        robot_summary[arm] = {
            "ee_pose_xyz_wxyz": [round(float(v), 5) for v in ee],
            "tcp_pose_xyz_wxyz": [round(float(v), 5) for v in tcp],
            "gripper_val": round(float(robot.get_left_gripper_val() if arm == "left" else robot.get_right_gripper_val()), 4),
            "is_open": bool(robot.is_left_gripper_open() if arm == "left" else robot.is_right_gripper_open()),
            "is_close": bool(robot.is_left_gripper_close() if arm == "left" else robot.is_right_gripper_close()),
            "actual_opening_m": tel.get("actual_opening_m"),
            "actual_opening_norm": tel.get("actual_opening_norm"),
            "max_jaw_width_m": tel.get("max_jaw_width_m"),
            "grasped_objects": grasped_objects,
            "finger_contacts": finger_contacts,
        }

    summary = {
        "task_name": str(getattr(task_env, "task_name", "")),
        "table_surface_z": table_z,
        "check_success": bool(task_env.check_success()),
        "plan_success": bool(getattr(task_env, "plan_success", True)),
        "robot": robot_summary,
        "objects": obj_summaries,
        "active_contacts": contact_pairs,
        "grippers_clear_of_objects": not any_gripper_contact,
    }
    idle_closed = [
        arm for arm in ("left", "right")
        if (not robot_summary[arm]["is_open"]) and (not robot_summary[arm]["grasped_objects"])
    ]
    if idle_closed:
        summary["idle_closed_grippers"] = idle_closed
    if tabletop:
        summary["tabletop_bounds"] = tabletop
    for arm in ("left", "right"):
        base = getattr(getattr(robot, f"{arm}_planner", None), "robot_origion_pose", None)
        if base is not None:
            summary["robot"][arm]["base_xyz"] = [round(float(v), 4) for v in base.p]
    return summary


def get_object_details(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
) -> Dict[str, Any]:
    """Return full real-time world-frame contact/functional/target points + `model_data*.json` descriptions."""
    if object_id not in objects:
        return {"error": f"Unknown object_id '{object_id}'. Valid IDs: {sorted(objects.keys())}"}

    obj = objects[object_id]
    wrapper = obj.wrapper
    cfg = getattr(wrapper, "config", None) or {}
    pose = wrapper.get_pose()

    def _collect_points(ptype: str, desc_keys: Sequence[str]) -> List[Dict[str, Any]]:
        n = _count_points(wrapper, ptype)
        descs = _get_descriptions(cfg, desc_keys)
        pts: List[Dict[str, Any]] = []
        for idx in range(n):
            try:
                mat = wrapper.get_point(ptype, idx, "matrix")
            except Exception:
                mat = None
            if mat is None:
                continue
            mat = np.asarray(mat, dtype=np.float64)
            if mat.shape != (4, 4):
                continue
            p_list = [round(float(v), 5) for v in mat[:3, 3]] + _mat_to_quat_wxyz(mat[:3, :3])
            pts.append(
                {
                    "id": idx,
                    "pose_xyz_wxyz": p_list,
                    "functional_axis_z": [round(float(v), 4) for v in mat[:3, 2]],
                    "description": descs[idx] if idx < len(descs) else "",
                }
            )
        return pts

    details: Dict[str, Any] = {
        "object_id": object_id,
        "model_name": obj.model_name,
        "actor_type": obj.actor_type,
        "pose_xyz_wxyz": _pose_to_list(pose),
        "bbox_world": _compute_world_bbox(obj),
        "contact_points": _collect_points(
            "contact", ("contact_points_discription", "contact_points_description")
        ),
        "functional_points": _collect_points(
            "functional", ("functional_point_discription", "functional_points_discription", "functional_point_description")
        ),
        "target_points": _collect_points(
            "target", ("target_point_discription", "target_points_discription", "target_point_description")
        ),
    }
    if obj.actor_type == "ArticulationActor":
        details["qpos"] = [round(float(v), 4) for v in wrapper.get_qpos()]
        details["qlimits"] = [[round(float(x), 4) for x in lim] for lim in wrapper.get_qlimits()]
        details["links"] = sorted(wrapper.link_dict.keys())
    if obj.solid_color_rgb is not None:
        details["solid_color_rgb"] = list(obj.solid_color_rgb)
    return details


# ----------------------------------------------------------------------------------------------
# Grasp candidate generation
# ----------------------------------------------------------------------------------------------


def _family_of(grasp_type: str) -> str:
    if grasp_type.startswith("part"):
        return grasp_type.split("_")[0]
    for prefix in ("contact_point", "solid_centroid", "top_down_edge", "tilted_edge", "top_down", "tilted", "side"):
        if grasp_type.startswith(prefix):
            return prefix
    return grasp_type.split("_")[0]


def _contact_point_grasp_frames(wrapper: Any) -> List[Tuple[int, np.ndarray]]:
    """Annotated contact points converted to RoboTwin grasp frames (world): (id, 4x4 with x=approach, y=jaw)."""
    frames: List[Tuple[int, np.ndarray]] = []
    for i in range(_count_points(wrapper, "contact")):
        try:
            M = wrapper.get_contact_point(i, "matrix")
        except Exception:
            M = None
        if M is None:
            continue
        M = np.asarray(M, dtype=np.float64)
        if M.shape != (4, 4) or not np.isfinite(M).all():
            continue
        frames.append((i, M @ _CONTACT_TO_GRASP))
    return frames


def _generate_grasp_specs(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
    arm_str: str,
    pre_grasp_dis: float,
    include_parts: bool = True,
    init_refs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    obj = objects[object_id]
    obb = _compute_world_obb(obj)
    if obb is None:
        return [], {"error": f"Object '{object_id}' has no OBB/extents metadata or collision geometry."}

    obj_up_z: Optional[float] = None
    if init_refs and object_id in init_refs:
        ref = init_refs[object_id]
        R_obj = _quat_wxyz_to_mat(obj.wrapper.get_pose().q)
        obj_up_z = float(R_obj[2, ref["up_axis"]] * ref["up_sign"])
    is_upright = (obj_up_z is None) or (obj_up_z >= 0.7)

    table_z = _table_z(task_env)
    center = obb["center_world"]
    axes = obb["axes_world"]
    half_ext = obb["half_extents"]
    bmin = obb["aabb_min"]
    bmax = obb["aabb_max"]
    max_jaw = float(gripper_telemetry(task_env, arm_str).get("max_jaw_width_m") or 0.08)
    shoulder = _arm_shoulder_xyz(task_env, arm_str)

    other_boxes: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for oid, o in objects.items():
        if oid == object_id:
            continue
        o_obb = _compute_world_obb(o)
        if o_obb is not None:
            other_boxes.append((oid, o_obb["aabb_min"], o_obb["aabb_max"]))

    parts: List[Dict[str, Any]] = []
    if include_parts:
        try:
            parts = extract_collision_parts(obj)
        except Exception:
            parts = []

    fp_positions: List[np.ndarray] = []
    if len(parts) >= 2 and hasattr(obj.wrapper, "get_functional_point"):
        for fi in range(_count_points(obj.wrapper, "functional")):
            fp = obj.wrapper.get_functional_point(fi, "list")
            if fp is not None and len(fp) >= 3:
                fp_positions.append(np.asarray(fp[:3], dtype=np.float64))

    def _inside_part(pt: np.ndarray) -> bool:
        for part in parts:
            local = part["axes_world"].T @ (pt - part["center_world"])
            if np.all(np.abs(local) <= part["half_extents"] + 1e-3):
                return True
        return False

    def _min_dist_to_parts(pt: np.ndarray) -> float:
        best_d = 1e9
        for part in parts:
            loc = part["axes_world"].T @ (pt - part["center_world"])
            gap = np.maximum(0.0, np.abs(loc) - part["half_extents"])
            best_d = min(best_d, float(np.linalg.norm(gap)))
        return best_d

    center_in_cavity = bool(len(parts) >= 2 and not _inside_part(center))
    arm_side_x = -1.0 if arm_str == "left" else 1.0
    long_axis_world = axes[:, int(np.argmax(half_ext))]

    def _span_along(direction: np.ndarray, axes_m: np.ndarray, half_m: np.ndarray) -> float:
        return float(2.0 * np.sum(half_m * np.abs(axes_m.T @ direction)))

    def _local_pinch_span(p_tcp: np.ndarray, R_ee: np.ndarray) -> Tuple[float, bool, bool]:
        """Measure actual solid span between the symmetric jaws at (p_tcp, R_ee) using convex collision parts.

        Returns `(span_m, empty_between_jaws, finger_landing_blocked)`.
        """
        obb_span = _span_along(R_ee[:, 1], axes, half_ext)
        if not parts:
            return obb_span, False, bool(obb_span > max_jaw * 1.04)
        half_open = 0.50 * max_jaw
        corridor: List[Tuple[float, float]] = []
        for part in parts:
            c_loc = R_ee.T @ (part["center_world"] - p_tcp)
            r_loc = np.abs(R_ee.T @ part["axes_world"]) @ part["half_extents"]
            if (c_loc[0] - r_loc[0] <= 0.026) and (c_loc[0] + r_loc[0] >= -0.036) and (c_loc[2] - r_loc[2] <= 0.018) and (c_loc[2] + r_loc[2] >= -0.018):
                corridor.append((float(c_loc[1] - r_loc[1]), float(c_loc[1] + r_loc[1])))
        if not corridor:
            return obb_span, True, False
        neg_blocked = any(lo < -half_open + 0.003 and hi > -half_open - 0.003 for lo, hi in corridor)
        pos_blocked = any(lo < half_open + 0.003 and hi > half_open - 0.003 for lo, hi in corridor)
        between = [(max(lo, -half_open), min(hi, half_open)) for lo, hi in corridor if lo < half_open - 0.003 and hi > -half_open + 0.003]
        if not between:
            return obb_span, True, bool(neg_blocked or pos_blocked)
        if neg_blocked or pos_blocked:
            full_w = max(hi for _, hi in corridor) - min(lo for lo, _ in corridor)
            return float(max(full_w, max_jaw * 1.08)), False, True
        pinch_w = max(hi for _, hi in between) - min(lo for lo, _ in between)
        return float(max(pinch_w, 0.002)), False, False

    raw_specs: List[Dict[str, Any]] = []
    oversized_specs: List[Dict[str, Any]] = []

    def _add_candidate(
        grasp_type: str,
        tcp_pos: np.ndarray,
        approach_dir: np.ndarray,
        jaw_hint: np.ndarray,
        priority: float,
        span_axes: Optional[np.ndarray] = None,
        span_half: Optional[np.ndarray] = None,
        hard_span: bool = False,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        R = _make_ee_frame(approach_dir, jaw_hint)
        if R is None:
            return
        x_ax = R[:, 0]
        if x_ax[2] > 0.25:  # never approach from below the object
            return
        p_tcp = np.asarray(tcp_pos, dtype=np.float64)
        p_ee_grasp = p_tcp - _EE_TO_TCP * x_ax
        p_ee_pre = p_tcp - (_EE_TO_TCP + float(pre_grasp_dis)) * x_ax

        # Table clearance hard filter (prevent slamming fingers or wrist into the tabletop)
        if p_tcp[2] < table_z + 0.010:
            return
        if p_ee_grasp[2] < table_z + 0.030 or p_ee_pre[2] < table_z + 0.035:
            return
        if float(np.linalg.norm(p_tcp[:2] - shoulder[:2])) > 0.95:
            return

        jaw_axis = R[:, 1]
        empty_between = False
        finger_blocked = False
        if span_axes is None:
            if parts and not (extra and extra.get("contact_point_id") is not None):
                if _min_dist_to_parts(p_tcp) > 0.035:
                    return
            span, empty_between, finger_blocked = _local_pinch_span(p_tcp, R)
        else:
            span = _span_along(jaw_axis, span_axes, span_half)
        if empty_between:
            return
        oversized = bool(finger_blocked or span > max_jaw * 1.04)
        if oversized and hard_span:
            return
        penalty = 0.0
        if span > 0.96 * max_jaw:
            penalty += 0.15 + max(0.0, span - max_jaw) * 18.0
        if oversized:
            penalty += 2.5
        if center_in_cavity and span_axes is None and float(np.linalg.norm(p_tcp - center)) < 0.030:
            penalty += 0.10 if not oversized else 0.65

        near_obstacle = False
        for _, ob_min, ob_max in other_boxes:
            if _point_in_inflated_aabb(p_ee_grasp, ob_min, ob_max, margin=0.015):
                near_obstacle = True
                penalty += 2.5
            if _point_in_inflated_aabb(p_ee_pre, ob_min, ob_max, margin=0.015):
                near_obstacle = True
                penalty += 2.5
            if _point_in_inflated_aabb(p_tcp, ob_min, ob_max, margin=0.005):
                near_obstacle = True
                penalty += 0.5

        near_fp = False
        if fp_positions and not (extra and extra.get("contact_point_id") is not None):
            if min(float(np.linalg.norm(p_tcp - fp_p)) for fp_p in fp_positions) < 0.035:
                near_fp = True
                if is_upright:
                    penalty += 1.6

        q_wxyz = _mat_to_quat_wxyz(R)
        spec = {
            "grasp_type": grasp_type,
            "family": _family_of(grasp_type),
            "priority": round(float(priority) + penalty, 4),
            "near_obstacle_aabb": near_obstacle,
            "tcp_xyz": [round(float(v), 5) for v in p_tcp],
            "jaw_span_m": round(span, 4),
            "oversized_jaw": oversized,
            "tcp_to_obb_center_m": round(float(np.linalg.norm(p_tcp - center)), 4),
            "pre_grasp_pose_xyz_wxyz": [round(float(v), 5) for v in p_ee_pre] + q_wxyz,
            "grasp_pose_xyz_wxyz": [round(float(v), 5) for v in p_ee_grasp] + q_wxyz,
        }
        if near_fp:
            spec["near_functional_point"] = True
        if extra:
            spec.update(extra)
        if oversized:
            oversized_specs.append(spec)
        else:
            raw_specs.append(spec)

    # 0. Annotated contact points re-used in the object's current pose (semantic pinch locations),
    #    approached along the annotated direction and along rotated directions around the jaw axis.
    for cp_id, G in _contact_point_grasp_frames(obj.wrapper):
        tcp = G[:3, 3]
        app0 = G[:3, 0]
        jaw = G[:3, 1]
        for base_sign in (1.0, -1.0):
            for deg in (0.0, 35.0, -35.0, 70.0, -70.0):
                app = _rot_about(jaw, np.radians(deg)) @ (base_sign * app0)
                pri = 0.85 + 0.04 * abs(deg) / 35.0 + (0.25 if base_sign < 0 else 0.0)
                _add_candidate(
                    f"contact_point_{cp_id}{'_rev' if base_sign < 0 else ''}_rot{int(deg)}",
                    tcp, app, jaw, pri, extra={"contact_point_id": cp_id},
                )

    # 1. Solid collision parts (exposed protrusions / open rims of hollow objects): pinch across the thin axis,
    #    requiring both open finger paths along +-jaw to be clear of the table and other parts of the object.
    def _inside_other_part(pt: np.ndarray, self_part: Dict[str, Any]) -> bool:
        for other in parts:
            if other is self_part:
                continue
            loc = other["axes_world"].T @ (pt - other["center_world"])
            if np.all(np.abs(loc) <= other["half_extents"] + 0.002):
                return True
        return False

    if len(parts) >= 2:
        ranked_parts: List[Tuple[float, Dict[str, Any], int, float]] = []
        for part in parts:
            half = part["half_extents"]
            thin = int(np.argmin(half))
            sh = np.sort(half)
            thin_w, mid_w, long_w = float(2.0 * sh[0]), float(2.0 * sh[1]), float(2.0 * sh[2])
            c_p = part["center_world"]
            if thin_w < 0.004 or thin_w > 0.70 * max_jaw or long_w < 0.015 or float(c_p[2]) < table_z + 0.025:
                continue
            p_score = max(0.0, mid_w - 0.045) * 18.0 - 2.0 * max(0.0, float(c_p[2] - center[2]))
            ranked_parts.append((p_score, part, thin, mid_w))
        ranked_parts.sort(key=lambda item: item[0])
        for part_rank, (p_score, part, thin, mid_w) in enumerate(ranked_parts[:6]):
            jaw = part["axes_world"][:, thin]
            c = part["center_world"]
            h_thin = float(part["half_extents"][thin])
            thin_w = 2.0 * h_thin
            finger_off = max(h_thin + 0.016, 0.026)
            depth_pen = max(0.0, p_score) * 0.5 + (0.08 if thin_w < 0.008 else 0.0)
            for a_lbl, a_vec, pri in (
                ("front", np.array([0.0, 0.45, -0.89]), 1.22),
                ("side_front", np.array([0.0, 0.94, -0.34]), 1.26),
                ("top", np.array([0.0, 0.0, -1.0]), 1.28),
                ("arm_side", np.array([-0.42 * arm_side_x, 0.25, -0.87]), 1.32),
            ):
                app = a_vec - np.dot(a_vec, jaw) * jaw
                n_app = float(np.linalg.norm(app))
                if n_app < 0.3:
                    continue
                app_u = app / n_app
                edge_pull = min(max(0.0, 0.5 * mid_w - 0.025), 0.016)
                tcp_part = c - edge_pull * app_u
                f_pts = [
                    tcp_part + finger_off * jaw,
                    tcp_part - finger_off * jaw,
                    tcp_part - 0.022 * app_u + finger_off * jaw,
                    tcp_part - 0.022 * app_u - finger_off * jaw,
                ]
                if any(float(fp[2]) < table_z + 0.008 or _inside_other_part(fp, part) for fp in f_pts):
                    continue
                _add_candidate(
                    f"part{part_rank}_{a_lbl}", tcp_part, app_u, jaw, pri + 0.04 * part_rank + depth_pen,
                    span_axes=part["axes_world"], span_half=part["half_extents"], hard_span=True,
                )

        # 1b. Solid-mass centroid & largest-part grasps (anchored on actual solid geometry, not outer OBB air).
        vols = np.array([max(float(p.get("volume_proxy", 1e-6)), 1e-6) for p in parts], dtype=np.float64)
        mass_center = np.sum([w * p["center_world"] for w, p in zip(vols, parts)], axis=0) / float(np.sum(vols))
        largest = parts[0]
        for c_lbl, c_pt in (("mass", mass_center), ("largest", largest["center_world"])):
            c_safe = np.array([c_pt[0], c_pt[1], max(float(c_pt[2]), table_z + 0.024)], dtype=np.float64)
            thin_ax = largest["axes_world"][:, int(np.argmin(largest["half_extents"]))]
            for a_lbl, a_vec, j_hint, pri in (
                ("top", np.array([0.0, 0.0, -1.0]), thin_ax, 1.18),
                ("front", np.array([0.0, 0.45, -0.89]), thin_ax, 1.24),
                ("side_front", np.array([0.0, 0.94, -0.34]), np.array([0.0, 0.0, 1.0]), 1.30),
            ):
                _add_candidate(f"solid_centroid_{c_lbl}_{a_lbl}", c_safe, a_vec, j_hint, pri)

    # Extract horizontal projections of OBB principal axes sorted by extent (thinnest first for easier jaw span)
    axis_order = np.argsort(half_ext)
    horiz_axes: List[Tuple[np.ndarray, float, int]] = []
    for ai in axis_order:
        v = axes[:, ai].copy()
        v_xy = np.array([v[0], v[1], 0.0], dtype=np.float64)
        n_xy = float(np.linalg.norm(v_xy))
        if n_xy > 0.25:
            horiz_axes.append((v_xy / n_xy, float(2.0 * half_ext[ai]), int(ai)))
    if not horiz_axes:
        horiz_axes = [(np.array([1.0, 0.0, 0.0]), 0.06, 0), (np.array([0.0, 1.0, 0.0]), 0.06, 1)]

    # 2. Top-down center grasps (aligned with OBB horizontal axes + cardinal yaw fallbacks)
    pose_origin = np.asarray(obj.wrapper.get_pose().p, dtype=np.float64)
    z_center_safe = max(float(center[2]), table_z + 0.024)
    z_upper_safe = max(float(bmax[2]) - 0.018, table_z + 0.024)
    td_app = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for rank, (h_ax, span, _) in enumerate(horiz_axes[:2]):
        ortho_ax = np.array([-h_ax[1], h_ax[0], 0.0], dtype=np.float64)
        for z_lbl, z_val, p_off in (("center", z_center_safe, 0.0), ("upper", z_upper_safe, 0.15)):
            tcp = np.array([center[0], center[1], z_val], dtype=np.float64)
            _add_candidate(f"top_down_{z_lbl}", tcp, td_app, h_ax, 1.0 + 0.1 * rank + p_off)
            _add_candidate(f"top_down_{z_lbl}_rot90", tcp, td_app, ortho_ax, 1.3 + 0.1 * rank + p_off)

    # 3. Tilted top-down center grasps (natural wrist approach from arm's side / robot front)
    tilt_dirs = [
        ("tilted_arm_side", np.array([-0.42 * arm_side_x, 0.25, -0.87]), 1.15),
        ("tilted_front", np.array([0.0, 0.45, -0.89]), 1.25),
        ("tilted_diag", np.array([-0.30 * arm_side_x, 0.40, -0.86]), 1.30),
    ]
    for t_lbl, app_v, pri in tilt_dirs:
        tcp = np.array([center[0], center[1], z_center_safe], dtype=np.float64)
        waist_t = _unit(np.cross(app_v, long_axis_world))
        if waist_t is not None:
            _add_candidate(f"{t_lbl}_waist", tcp, app_v, waist_t, pri - 0.03)
        _add_candidate(t_lbl, tcp, app_v, horiz_axes[0][0], pri)
        if len(horiz_axes) > 1:
            _add_candidate(f"{t_lbl}_alt", tcp, app_v, horiz_axes[1][0], pri + 0.2)

    # 4. Top-down & tilted OBB rim/edge pinch grasps (works for hollow, wide, or tipped objects!)
    for rank, (h_ax, span, ai) in enumerate(horiz_axes[:2]):
        edge_offset = min(float(half_ext[ai]) * 0.72, 0.055)
        if edge_offset < 0.015:
            continue
        ortho_ax = np.array([-h_ax[1], h_ax[0], 0.0], dtype=np.float64)
        for sign in (-1.0, 1.0):
            p_edge = np.array(
                [center[0] + sign * edge_offset * h_ax[0], center[1] + sign * edge_offset * h_ax[1], z_upper_safe],
                dtype=np.float64,
            )
            _add_candidate("top_down_edge", p_edge, td_app, h_ax, 1.45 + 0.1 * rank)
            _add_candidate("tilted_edge", p_edge, np.array([-0.35 * arm_side_x, 0.25, -0.90]), h_ax, 1.55 + 0.1 * rank)
            _add_candidate("top_down_edge_ortho", p_edge, td_app, ortho_ax, 1.75 + 0.1 * rank)

    # 5. Side approaches: center + chord depths measured from the near surface along the approach,
    #    with horizontal, vertical, and OBB-thin-axis jaw orientations.
    side_approaches = [
        ("side_front_reach", np.array([0.0, 0.94, -0.34]), 1.40),
        ("side_front_arm_reach", np.array([-0.35 * arm_side_x, 0.88, -0.32]), 1.45),
        ("side_front_arm", np.array([-0.55 * arm_side_x, 0.72, -0.42]), 1.55),
        ("side_arm_inward", np.array([-0.88 * arm_side_x, 0.25, -0.40]), 1.65),
        ("side_arm_flat", np.array([-0.94 * arm_side_x, 0.18, -0.28]), 1.75),
    ]
    for s_lbl, s_raw, pri in side_approaches:
        s_app = s_raw / np.linalg.norm(s_raw)
        front_support = float(np.sum(half_ext * np.abs(axes.T @ s_app)))
        pts: List[Tuple[str, np.ndarray, float]] = [("center", center.copy(), 0.0)]
        for depth in (0.015, 0.025, 0.040):
            if front_support - depth > 0.005:
                pts.append((f"chord{int(round(depth * 1000))}", center - (front_support - depth) * s_app, 0.05))
        # Legacy near-face point (kept for backward compatibility of candidate families)
        near_y = max(float(bmin[1]) + 0.025, float(center[1]) - 0.050)
        pts.append(("near_face", np.array([pose_origin[0], min(float(pose_origin[1]), near_y), center[2]]), 0.12))
        # OBB thin axis perpendicular to this approach
        best_axis = None
        best_half = 1e9
        for ai in range(3):
            v = axes[:, ai] - np.dot(axes[:, ai], s_app) * s_app
            if np.linalg.norm(v) > 0.5 and half_ext[ai] < best_half:
                best_half = float(half_ext[ai])
                best_axis = v / np.linalg.norm(v)
        waist_jaw = _unit(np.cross(s_app, long_axis_world))
        for pt_lbl, tcp, pt_pen in pts:
            tcp = tcp.copy()
            tcp[2] = max(float(tcp[2]), table_z + 0.030)
            horiz_jaw = np.cross(np.array([0.0, 0.0, 1.0]), s_app)
            if waist_jaw is not None:
                _add_candidate(f"{s_lbl}_{pt_lbl}_wjaw", tcp, s_app, waist_jaw, pri + pt_pen - 0.08)
            _add_candidate(f"{s_lbl}_{pt_lbl}_hjaw", tcp, s_app, horiz_jaw, pri + pt_pen)
            _add_candidate(f"{s_lbl}_{pt_lbl}_vjaw", tcp, s_app, np.array([0.0, 0.0, 1.0]), pri + pt_pen + 0.15)
            if best_axis is not None:
                _add_candidate(f"{s_lbl}_{pt_lbl}_ojaw", tcp, s_app, best_axis, pri + pt_pen - 0.05)
            if pt_lbl == "near_face":
                _add_candidate("tilted_front_near", tcp, np.array([0.0, 0.58, -0.81]), horiz_axes[0][0], 1.35)
                _add_candidate("tilted_diag_near", tcp, np.array([-0.28 * arm_side_x, 0.55, -0.78]), horiz_axes[0][0], 1.38)
                if waist_jaw is not None:
                    _add_candidate("tilted_front_near_waist", tcp, np.array([0.0, 0.58, -0.81]), waist_jaw, 1.32)

    # Deduplicate near-identical candidates; keep oversized-jaw candidates ONLY if valid-span pool is tiny.
    source_specs = sorted(raw_specs, key=lambda x: x["priority"])
    if len(source_specs) < 6:
        source_specs = source_specs + sorted(oversized_specs, key=lambda x: x["priority"])
    deduped: List[Dict[str, Any]] = []
    for c in source_specs:
        p_g = np.asarray(c["grasp_pose_xyz_wxyz"][:3], dtype=np.float64)
        q_g = np.asarray(c["grasp_pose_xyz_wxyz"][3:], dtype=np.float64)
        is_dup = False
        for prev in deduped:
            pp = np.asarray(prev["grasp_pose_xyz_wxyz"][:3], dtype=np.float64)
            pq = np.asarray(prev["grasp_pose_xyz_wxyz"][3:], dtype=np.float64)
            if float(np.linalg.norm(p_g - pp)) < 0.012 and abs(float(np.dot(q_g, pq))) > 0.985:
                is_dup = True
                break
        if not is_dup:
            deduped.append(c)

    meta = {
        "table_surface_z": round(table_z, 4),
        "obb_center_world": [round(float(v), 4) for v in center],
        "obb_full_extents": [round(float(v), 4) for v in obb["full_extents"]],
        "max_jaw_width_m": round(max_jaw, 4),
        "obb_center_in_cavity": center_in_cavity,
        "num_collision_parts": len(parts),
    }
    return deduped, meta


def _diverse_order(specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Round-robin over grasp families within primary low-penalty tier first, then wide/fallback tier."""
    if not specs:
        return []
    ordered = sorted(specs, key=lambda x: x["priority"])
    cutoff = float(ordered[0]["priority"]) + 0.95

    def _round_robin(bucket: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_family: Dict[str, List[Dict[str, Any]]] = {}
        order: List[str] = []
        for s in bucket:
            fam = s.get("family", "other")
            if fam not in by_family:
                by_family[fam] = []
                order.append(fam)
            by_family[fam].append(s)
        res: List[Dict[str, Any]] = []
        while any(by_family.values()):
            for fam in order:
                if by_family[fam]:
                    res.append(by_family[fam].pop(0))
        return res

    tier1 = [s for s in ordered if float(s["priority"]) <= cutoff]
    tier2 = [s for s in ordered if float(s["priority"]) > cutoff]
    return _round_robin(tier1) + _round_robin(tier2)


def _propose_obb_grasps_single_arm(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
    arm_str: str,
    pre_grasp_dis: float,
    max_candidates: int,
    check_ik: bool,
    init_refs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    specs, meta = _generate_grasp_specs(task_env, objects, object_id, arm_str, pre_grasp_dis, init_refs=init_refs)
    if "error" in meta:
        return {"error": meta["error"]}
    base: Dict[str, Any] = {"object_id": object_id, "arm": arm_str, **meta, "total_generated": len(specs)}
    if not check_ik:
        out_cands = [dict(c) for c in _diverse_order(specs)[: int(max_candidates)]]
        for i, c in enumerate(out_cands):
            c.pop("oversized_jaw", None)
            c["candidate_id"] = i
            c["arm"] = arm_str
        return {**base, "num_feasible": len(out_cands), "candidates": out_cands}

    # Pre-grasp feasibility in cuRobo batches (cheap), capped to the best-ranked specs per family.
    ranked = _diverse_order(specs)[:90]
    pre_q = _plan_batch_pre(task_env, arm_str, [c["pre_grasp_pose_xyz_wxyz"] for c in ranked])
    pre_ok = [(c, q) for c, q in zip(ranked, pre_q) if q is not None]

    feasible_valid: List[Dict[str, Any]] = []
    feasible_over: List[Dict[str, Any]] = []
    for c, q in pre_ok:  # already in diverse round-robin order
        if c.get("oversized_jaw") and len(feasible_valid) >= 4:
            continue
        seq = plan_pose_sequence(task_env, arm_str, [(c["grasp_pose_xyz_wxyz"], None)], start_qpos=q)
        if not seq["ok"]:
            continue
        entry = dict(c)
        entry.pop("oversized_jaw", None)
        entry["arm"] = arm_str
        entry["ik_feasible"] = True
        entry["grasp_plan_waypoints"] = seq["waypoints"][0] if seq["waypoints"] else None
        if c.get("oversized_jaw"):
            feasible_over.append(entry)
        else:
            feasible_valid.append(entry)
        if len(feasible_valid) >= int(max_candidates):
            break
    feasible = _diverse_order(feasible_valid)
    if len(feasible) < 4 and feasible_over:
        feasible = (feasible + _diverse_order(feasible_over))[: int(max_candidates)]
    for i, c in enumerate(feasible):
        c["candidate_id"] = i
    return {**base, "pre_grasp_feasible": len(pre_ok), "num_feasible": len(feasible), "candidates": feasible}


def propose_obb_grasps(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
    arm: str,
    pre_grasp_dis: float = 0.07,
    max_candidates: int = 12,
    check_ik: bool = True,
    init_refs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Task-agnostic 6-DoF grasp generator for objects in arbitrary poses, verified sequentially with cuRobo.

    Families: annotated contact points re-posed to the live object, solid collision-part pinches
    (walls/rims/protrusions of hollow objects), OBB top-down / tilted / edge, and side approaches at the
    center and at chord depths behind the near surface with horizontal / vertical / thin-axis jaws.
    Candidates exceeding the physical jaw width are penalised (OBB) or rejected (collision parts).
    `arm` may be 'left', 'right' or 'auto' (both arms, merged by priority).
    """
    if object_id not in objects:
        return {"error": f"Unknown object_id '{object_id}'. Valid IDs: {sorted(objects.keys())}"}
    arm_str = str(arm).lower()
    if arm_str not in ("left", "right", "auto"):
        return {"error": f"Invalid arm '{arm}'. Must be 'left', 'right' or 'auto'."}
    if arm_str != "auto":
        single = _propose_obb_grasps_single_arm(
            task_env, objects, object_id, arm_str, pre_grasp_dis, max_candidates, check_ik, init_refs=init_refs
        )
        if "error" not in single and int(single.get("num_feasible", 0)) <= 4:
            single["reach_warning"] = (
                "Few/no IK-feasible grasps; object may be near workspace edge — consider compute_geometry(op='propose_pull_closer')."
            )
        return single

    per_arm = {
        a: _propose_obb_grasps_single_arm(
            task_env, objects, object_id, a, pre_grasp_dis, max_candidates, check_ik, init_refs=init_refs
        )
        for a in ("left", "right")
    }
    errors = [r["error"] for r in per_arm.values() if "error" in r]
    if len(errors) == 2:
        return {"error": errors[0]}
    merged: List[Dict[str, Any]] = []
    for r in per_arm.values():
        merged.extend(r.get("candidates", []))
    valid_merged = [c for c in merged if float(c.get("jaw_span_m", 0.0)) <= float(any_r_max_jaw := max(
        (float(r.get("max_jaw_width_m") or 0.09) for r in per_arm.values() if "error" not in r), default=0.09
    )) * 1.04]
    if len(valid_merged) >= 4:
        merged = valid_merged
    merged = _diverse_order(merged)[: int(max_candidates)]
    for i, c in enumerate(merged):
        c["candidate_id"] = i
    any_r = next(r for r in per_arm.values() if "error" not in r)
    per_arm_counts = {a: r.get("num_feasible", 0) for a, r in per_arm.items()}
    out = {
        "object_id": object_id,
        "arm": "auto",
        "table_surface_z": any_r.get("table_surface_z"),
        "obb_center_world": any_r.get("obb_center_world"),
        "obb_full_extents": any_r.get("obb_full_extents"),
        "max_jaw_width_m": any_r.get("max_jaw_width_m"),
        "obb_center_in_cavity": any_r.get("obb_center_in_cavity"),
        "per_arm_num_feasible": per_arm_counts,
        "total_generated": sum(r.get("total_generated", 0) for r in per_arm.values()),
        "pre_grasp_feasible": sum(r.get("pre_grasp_feasible", 0) for r in per_arm.values()),
        "num_feasible": len(merged),
        "candidates": merged,
    }
    if len(merged) <= 4 or any(c == 0 for c in per_arm_counts.values()):
        out["reach_warning"] = (
            "Few/no IK-feasible grasps; object may be near workspace edge — consider compute_geometry(op='propose_pull_closer')."
        )
    return out


def native_grasp_plan(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
    arm: str,
    pre_grasp_dis: float = 0.06,
    grasp_dis: float = 0.0,
    contact_point_id: Any = None,
) -> Dict[str, Any]:
    """Resolve a native contact-point grasp robustly (read-only).

    Mirrors RoboTwin's contact-point grasp frames, but additionally tries the 180-degree jaw roll,
    rejects grasp poses whose TCP would be below the table, verifies the pre-grasp -> grasp path
    sequentially, and falls back to an unconstrained approach when the partial-pose constraint is
    infeasible. Returns explicit poses and whether the approach move is position-constrained.
    """
    obj = objects[object_id]
    wrapper = obj.wrapper
    table_z = _table_z(task_env)
    ids: Optional[List[int]] = None
    if contact_point_id is not None:
        ids = [int(x) for x in contact_point_id] if isinstance(contact_point_id, (list, tuple)) else [int(contact_point_id)]
    frames = [(i, G) for i, G in _contact_point_grasp_frames(wrapper) if ids is None or i in ids]
    if not frames:
        return {"ok": False, "reason": "no_contact_points"}
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    rotate_num = _rotate_num()
    rotate_lim = getattr(task_env.robot, f"{arm}_rotate_lim", [0.0, 0.0]) or [0.0, 0.0]
    candidates: List[Tuple[int, List[float], List[float]]] = []
    for cp_id, G in frames:
        for G_use in (G, G @ flip):
            center = G_use[:3, 3].tolist() + _mat_to_quat_wxyz(G_use[:3, :3])
            jaw_world = G_use[:3, :3] @ np.array([0.0, 1.0, 0.0])
            tcp = np.asarray(center[:3])
            for k in range(rotate_num):
                theta = float(rotate_lim[0]) + (float(rotate_lim[1]) - float(rotate_lim[0])) * k / max(rotate_num, 1)
                # Same convention as transforms.rotate_along_axis(axis_type='target', towards=[0,-1,0]):
                # rotate about the grasp frame's jaw axis through the contact point, keeping the pre-grasp
                # standoff on the robot side.
                Rk = _rot_about(jaw_world, theta) @ G_use[:3, :3]
                if float(np.dot(-Rk[:, 0], np.array([0.0, -1.0, 0.0]))) < 0.0:
                    Rk = _rot_about(jaw_world, -theta) @ G_use[:3, :3]
                x_ax = Rk[:, 0]
                pre = tcp - (_EE_TO_TCP + float(pre_grasp_dis)) * x_ax
                grasp = tcp - (_EE_TO_TCP + float(grasp_dis)) * x_ax
                if x_ax[2] > 0.25 or tcp[2] < table_z + 0.008 or grasp[2] < table_z + 0.02 or pre[2] < table_z + 0.03:
                    continue
                q = _mat_to_quat_wxyz(Rk)
                candidates.append((cp_id, pre.tolist() + q, grasp.tolist() + q))
    if not candidates:
        return {"ok": False, "reason": "all_contact_grasps_below_table_or_from_below"}
    pre_q = _plan_batch_pre(task_env, arm, [c[1] for c in candidates])
    cur_q = np.asarray(_arm_entity(task_env, arm).get_qpos(), dtype=np.float64)
    feasible_pre = [
        (float(np.linalg.norm(np.asarray(q, dtype=np.float64) - cur_q)), cand, q)
        for cand, q in zip(candidates, pre_q)
        if q is not None
    ]
    feasible_pre.sort(key=lambda item: item[0])
    last_failure: Dict[str, Any] = {"reason": "no_ik_for_pre_grasp"}
    for _, (cp_id, pre, grasp), q in feasible_pre:
        if abs(float(pre_grasp_dis) - float(grasp_dis)) < 1e-9:
            return {"ok": True, "contact_point_id": cp_id, "pre_grasp_pose": pre, "grasp_pose": grasp, "constrained": False, "single_move": True}
        seq = plan_pose_sequence(task_env, arm, [(grasp, [1, 1, 1, 0, 0, 0])], start_qpos=q)
        if seq["ok"]:
            return {"ok": True, "contact_point_id": cp_id, "pre_grasp_pose": pre, "grasp_pose": grasp, "constrained": True, "single_move": False}
        seq_free = plan_pose_sequence(task_env, arm, [(grasp, None)], start_qpos=q)
        if seq_free["ok"]:
            return {"ok": True, "contact_point_id": cp_id, "pre_grasp_pose": pre, "grasp_pose": grasp, "constrained": False, "single_move": False}
        last_failure = {"reason": "grasp_pose_unreachable_from_pre_grasp", "solver_status": seq["solver_status"]}
    return {"ok": False, **last_failure}


# ----------------------------------------------------------------------------------------------
# Numerically safe placement (replacement for RoboTwin get_place_pose) with upright handling and IK sweeps
# ----------------------------------------------------------------------------------------------


def _object_place_rotation(
    start_R: np.ndarray,
    target_R: np.ndarray,
    z_axis_local: np.ndarray,
    constrain: str,
    align_axis: Any = None,
    actor_axis: Any = (1.0, 0.0, 0.0),
    actor_axis_type: str = "actor",
) -> np.ndarray:
    """Safe re-implementation of RoboTwin transforms.get_place_pose rotation logic."""
    tz = target_R[:, 2]
    tx, ty = target_R[:, 0], target_R[:, 1]
    R = _safe_align_matrix(start_R @ z_axis_local, tz) @ start_R
    if constrain == "align":
        if align_axis is None:
            A = target_R @ np.array([[1.0], [0.0], [0.0]])
        else:
            A = np.asarray(align_axis, dtype=np.float64).reshape(-1, 3).T
        norms = np.linalg.norm(A, axis=0)
        keep = norms > 1e-9
        if np.any(keep):
            A = A[:, keep] / norms[keep]
            a_vec = R @ np.asarray(actor_axis, dtype=np.float64) if actor_axis_type == "actor" else np.asarray(actor_axis, dtype=np.float64)
            idx = int(np.argmax(a_vec.reshape(3) @ A))
            a_xy = _project_to_plane(a_vec.reshape(3), tx, ty)
            b_xy = _project_to_plane(A[:, idx], tx, ty)
            if _unit(a_xy) is not None and _unit(b_xy) is not None:
                R = _safe_align_matrix(a_xy, b_xy) @ R
    return R


def _ee_pose_for_object_placement(
    actor_T: np.ndarray,
    start_T: np.ndarray,
    place_p: np.ndarray,
    place_R: np.ndarray,
    ee_pose7: Sequence[float],
    pre_dis: float,
    approach_vec: Optional[np.ndarray],
) -> List[float]:
    """EE pose that brings the start frame (actor origin or functional point) to (place_p, place_R).

    `approach_vec` is the world insertion direction (pre pose = final - pre_dis * approach_vec);
    None means RoboTwin's 'grasp' axis (from the EE toward the actor origin).
    """
    start_R = start_T[:3, :3]
    start2target = place_R @ start_R.T
    actor_p = actor_T[:3, 3]
    target_point = start2target @ (actor_p - start_T[:3, 3]) + place_p
    ee_p = np.asarray(ee_pose7[:3], dtype=np.float64)
    R_ee = _quat_wxyz_to_mat(ee_pose7[3:7])
    target_grasp = start2target @ R_ee
    bias_local = R_ee.T @ (actor_p - ee_p)
    grasp_bias = target_grasp @ bias_local
    if approach_vec is None:
        d = _unit(grasp_bias)
        if d is None:
            d = target_grasp[:, 0]
    else:
        d = _unit(approach_vec)
        if d is None:
            d = target_grasp[:, 0]
    pos = target_point - grasp_bias - float(pre_dis) * d
    return [float(v) for v in pos] + [float(v) for v in t3d.quaternions.mat2quat(target_grasp)]


def plan_safe_placement(
    actor_T: np.ndarray,
    fp_T: Optional[np.ndarray],
    ee_pose7: Sequence[float],
    target_pose7: Sequence[float],
    constrain: str = "auto",
    pre_dis: float = 0.06,
    dis: float = 0.0,
    pre_dis_axis: Any = "grasp",
    up_local: Optional[np.ndarray] = None,
    arm: str = "left",
) -> Dict[str, Any]:
    """Pure geometry (no simulator): ordered candidate placements for an object held at `ee_pose7`.

    Returns `{'mode', 'orientation_autocorrected', 'candidates': [{offset_deg, pre_pose, final_pose,
    object_pose, functional_point_xyz}]}` with the RoboTwin-equivalent candidate first.
    """
    target_T = _pose7_to_T(target_pose7)
    target_R = target_T[:3, :3].copy()
    actor_R = actor_T[:3, :3]
    mode = "native"
    autocorrected = False
    start_T = actor_T if fp_T is None else fp_T
    sweep_axis = target_R[:, 2].copy()

    if fp_T is None:
        z_axis_local = up_local if up_local is not None else np.array([0.0, 1.0, 0.0])
        target_up_obj = target_R @ z_axis_local
        tz = target_R[:, 2]
        if up_local is not None and float(np.dot(target_up_obj, _WORLD_UP)) > 0.95:
            mode = "object_frame"  # caller passed a desired object orientation that is upright
        elif abs(float(np.dot(tz, _WORLD_UP))) >= 0.9:
            mode = "support_up"
            if float(np.dot(tz, _WORLD_UP)) < 0.0:
                target_R = target_R @ np.diag([1.0, -1.0, -1.0])  # 180 deg about target x: support normal up
                autocorrected = True
        elif constrain == "free":
            # Flat-support placement with arbitrary/tilted quaternion: keep vertical descent & world-Z yaw sweep.
            mode = "flat_free"
        if mode in ("object_frame", "support_up", "flat_free"):
            sweep_axis = _WORLD_UP.copy()
    else:
        z_axis_local = np.array([0.0, 0.0, 1.0])
        fp_z_obj = actor_R.T @ fp_T[:3, 2]
        tz = target_R[:, 2]
        if up_local is not None and float(np.dot(fp_z_obj, up_local)) < -0.9 and float(np.dot(tz, _WORLD_UP)) > 0.9:
            # Bottom-type functional point (axis points out of the support face) with an upward target axis:
            # RoboTwin convention requires the target axis to point into the support, so flip it.
            target_R = target_R @ np.diag([1.0, -1.0, -1.0])
            mode = "support_flip"
            autocorrected = True
        sweep_axis = target_R[:, 2].copy()

    # Base orientation (RoboTwin-equivalent apart from the corrections above)
    if mode == "object_frame":
        base_R = target_R.copy()
        if constrain == "free" and up_local is not None:
            # keep current heading, only enforce upright
            cur_up = actor_R @ up_local
            base_R = _safe_align_matrix(cur_up, _WORLD_UP) @ actor_R
    elif mode == "flat_free":
        base_R = target_R.copy()
    elif constrain == "auto":
        ee_p = np.asarray(ee_pose7[:3], dtype=np.float64)
        grasp_vec = start_T[:3, 3] - ee_p
        if abs(float(np.dot(grasp_vec, _WORLD_UP))) <= 0.1:
            base_R = _object_place_rotation(
                start_T[:3, :3], target_R, z_axis_local, "align",
                align_axis=[1, 1, 0] if arm == "left" else [-1, 1, 0], actor_axis=grasp_vec, actor_axis_type="world",
            )
        else:
            cam = _quat_wxyz_to_mat(ee_pose7[3:7])[:, 2]
            base_R = _object_place_rotation(
                start_T[:3, :3], target_R, z_axis_local, "align",
                align_axis=[0, 1, 0], actor_axis=cam, actor_axis_type="world",
            )
    else:
        base_R = _object_place_rotation(start_T[:3, :3], target_R, z_axis_local, constrain)
    place_p = target_T[:3, 3]

    if constrain == "free":
        offsets = [0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 135.0, -135.0, 180.0]
    elif constrain == "auto":
        offsets = [0.0, 15.0, -15.0, 30.0, -30.0]
    else:  # align / exact
        offsets = [0.0, 12.0, -12.0, 24.0, -24.0]

    if fp_T is None and mode in ("object_frame", "support_up", "flat_free") and isinstance(pre_dis_axis, str):
        # Always descend vertically onto flat supports/stacks instead of sweeping sideways along a side grasp.
        approach = -_WORLD_UP
    elif isinstance(pre_dis_axis, str) and pre_dis_axis == "grasp":
        approach = None
    elif isinstance(pre_dis_axis, str) and pre_dis_axis == "fp":
        approach = target_R[:, 2]
    else:
        vec = _unit(pre_dis_axis)
        approach = target_R @ vec if vec is not None else None

    ee_p = np.asarray(ee_pose7[:3], dtype=np.float64)
    R_ee = _quat_wxyz_to_mat(ee_pose7[3:7])
    bias_local = R_ee.T @ (actor_T[:3, 3] - ee_p)

    cands: List[Dict[str, Any]] = []
    for deg in offsets:
        Rz = _rot_about(sweep_axis, np.radians(deg))
        place_R = Rz @ base_R
        appr = approach if approach is None or mode in ("object_frame", "support_up", "flat_free") else Rz @ approach
        pre_pose = _ee_pose_for_object_placement(actor_T, start_T, place_p, place_R, ee_pose7, pre_dis, appr)
        final_pose = _ee_pose_for_object_placement(actor_T, start_T, place_p, place_R, ee_pose7, dis, appr)
        start2target = place_R @ start_T[:3, :3].T
        target_grasp = start2target @ R_ee
        if appr is None:
            d_world = _unit(target_grasp @ bias_local)
            if d_world is None:
                d_world = target_grasp[:, 0]
        else:
            d_world = _unit(appr)
            if d_world is None:
                d_world = target_grasp[:, 0]
        pre_fp_p = place_p - float(pre_dis) * d_world
        final_fp_p = place_p - float(dis) * d_world
        obj_p = start2target @ (actor_T[:3, 3] - start_T[:3, 3]) + final_fp_p
        obj_R = start2target @ actor_R
        cands.append(
            {
                "offset_deg": deg,
                "pre_pose": [round(v, 6) for v in pre_pose],
                "final_pose": [round(v, 6) for v in final_pose],
                "object_pose": [round(float(v), 5) for v in obj_p] + _mat_to_quat_wxyz(obj_R),
                "pre_functional_point_xyz": [round(float(v), 5) for v in pre_fp_p],
                "functional_point_xyz": [round(float(v), 5) for v in final_fp_p],
            }
        )
    return {"mode": mode, "orientation_autocorrected": autocorrected, "candidates": cands}


def compute_safe_place_poses(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    init_refs: Optional[Dict[str, Dict[str, Any]]],
    object_id: str,
    arm: str,
    target_pose: Sequence[float],
    constrain: str = "auto",
    functional_point_id: Optional[int] = None,
    pre_dis: float = 0.06,
    dis: float = 0.0,
    pre_dis_axis: Any = "grasp",
    retreat_dis: float = 0.0,
    verify: bool = True,
) -> Dict[str, Any]:
    """Live, IK-verified placement for an object currently held by `arm` (never raises LinAlgError).

    Sweeps yaw (free/auto) or small roll (align) offsets about the support/target axis and returns the
    first candidate whose pre -> final (-> retreat) EE path is sequentially feasible. If none is
    feasible, the RoboTwin-equivalent candidate is returned with `feasible=False` and diagnostics.
    """
    obj = objects[object_id]
    wrapper = obj.wrapper
    actor_T = np.asarray(wrapper.get_pose().to_transformation_matrix(), dtype=np.float64)
    fp_T = None
    if functional_point_id is not None:
        fp_mat = wrapper.get_functional_point(int(functional_point_id), "matrix")
        if fp_mat is None:
            raise ValueError(f"No functional point {functional_point_id} on {object_id}")
        fp_T = np.asarray(fp_mat, dtype=np.float64)
    ee7 = task_env.robot.get_left_ee_pose() if arm == "left" else task_env.robot.get_right_ee_pose()
    geo = plan_safe_placement(
        actor_T, fp_T, ee7, target_pose, constrain=constrain, pre_dis=pre_dis, dis=dis,
        pre_dis_axis=pre_dis_axis, up_local=_up_local(init_refs, object_id), arm=arm,
    )
    out: Dict[str, Any] = {
        "mode": geo["mode"],
        "orientation_autocorrected": geo["orientation_autocorrected"],
        "candidates_tested": 0,
    }

    def _with_retreat(c: Dict[str, Any], ret_d: float) -> List[Tuple[List[float], None]]:
        steps = [(c["pre_pose"], None), (c["final_pose"], None)]
        if ret_d > 0.0:
            R_f = _quat_wxyz_to_mat(c["final_pose"][3:7])
            r_p = np.asarray(c["final_pose"][:3]) - float(ret_d) * R_f[:, 0]
            c["retreat_pose"] = [round(float(v), 6) for v in r_p] + list(c["final_pose"][3:7])
            steps.append((c["retreat_pose"], None))
        else:
            c.pop("retreat_pose", None)
        return steps

    req_retreat = max(0.0, float(retreat_dis or 0.0))
    first = geo["candidates"][0]
    if not verify:
        _with_retreat(first, req_retreat)
        out.update(feasible=None, effective_retreat_dis=req_retreat, retreat_fallback=False, **first)
        return out

    retreat_schedule = [req_retreat]
    if req_retreat > 0.0:
        half_r = round(0.5 * req_retreat, 4)
        if half_r >= 0.02 and half_r < req_retreat - 1e-6:
            retreat_schedule.append(half_r)
        retreat_schedule.append(0.0)

    first_failure: Optional[Dict[str, Any]] = None
    pre_q = _plan_batch_pre(task_env, arm, [c["pre_pose"] for c in geo["candidates"]])
    for r_idx, eff_retreat in enumerate(retreat_schedule):
        for c, q in zip(geo["candidates"], pre_q):
            if r_idx == 0:
                out["candidates_tested"] += 1
            steps = _with_retreat(c, eff_retreat)
            if q is None:
                if first_failure is None:
                    seq = plan_pose_sequence(task_env, arm, steps[:1])
                    first_failure = {"failed_step": "pre", "solver_status": seq.get("solver_status"), "planner_status": seq.get("planner_status")}
                continue
            seq = plan_pose_sequence(task_env, arm, steps[1:], start_qpos=q)
            if seq["ok"]:
                out.update(
                    feasible=True,
                    effective_retreat_dis=eff_retreat,
                    retreat_fallback=bool(eff_retreat < req_retreat - 1e-6),
                    **c,
                )
                return out
            if first_failure is None:
                names = ["final", "retreat"]
                first_failure = {
                    "failed_step": names[min(int(seq["failed_step"] or 0), 1)],
                    "solver_status": seq.get("solver_status"),
                    "planner_status": seq.get("planner_status"),
                }
        # Only fall back to shorter retreat if at least one candidate reached the retreat stage
        if not any(q is not None for q in pre_q):
            break
    _with_retreat(first, req_retreat)
    out.update(feasible=False, effective_retreat_dis=req_retreat, retreat_fallback=False, **first)
    if first_failure:
        out.update(first_failure)
    out["base_horizontal_distance_m"] = _base_horizontal_distance(task_env, arm, first["final_pose"][:3])
    return out


# ----------------------------------------------------------------------------------------------
# Reorientation / handover / pull-closer proposals (read-only)
# ----------------------------------------------------------------------------------------------


def _object_rest_height(obj: DiscoveredObject, R_world: np.ndarray, table_z: float) -> Optional[float]:
    """Origin z such that the object's lowest bounding point rests on the table for orientation R_world."""
    box = _object_local_box(obj)
    if box is None:
        return None
    center_local, half = box
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    pts = (R_world @ (corners * half + center_local).T).T
    return float(table_z - pts[:, 2].min() + 0.004)


def _hypothetical_grasps(
    obj: DiscoveredObject, T_obj_now: np.ndarray, T_obj_hyp: np.ndarray, arm: str, pre_dis: float, table_z: float
) -> List[Dict[str, Any]]:
    """Grasp specs for the object if it were at T_obj_hyp (contact points + OBB top/tilted)."""
    rel = T_obj_hyp @ np.linalg.inv(T_obj_now)
    specs: List[Dict[str, Any]] = []
    arm_side_x = -1.0 if arm == "left" else 1.0

    def _emit(tcp: np.ndarray, app: np.ndarray, jaw: np.ndarray, label: str, pri: float, cp_id: Optional[int]) -> None:
        R = _make_ee_frame(app, jaw)
        if R is None or R[2, 0] > 0.25:
            return
        pre = tcp - (_EE_TO_TCP + pre_dis) * R[:, 0]
        grasp = tcp - _EE_TO_TCP * R[:, 0]
        if tcp[2] < table_z + 0.010 or grasp[2] < table_z + 0.03 or pre[2] < table_z + 0.035:
            return
        q = _mat_to_quat_wxyz(R)
        specs.append(
            {
                "label": label, "priority": pri, "contact_point_id": cp_id,
                "pre_grasp_pose_xyz_wxyz": [round(float(v), 5) for v in pre] + q,
                "grasp_pose_xyz_wxyz": [round(float(v), 5) for v in grasp] + q,
            }
        )

    for cp_id, G in _contact_point_grasp_frames(obj.wrapper):
        Gh = rel @ G
        for deg in (0.0, 35.0, -35.0):
            app = _rot_about(Gh[:3, 1], np.radians(deg)) @ Gh[:3, 0]
            _emit(Gh[:3, 3], app, Gh[:3, 1], f"contact_point_{cp_id}_rot{int(deg)}", 0.9 + abs(deg) / 100.0, cp_id)
    box = _object_local_box(obj)
    if box is not None:
        center_local, half = box
        c = T_obj_hyp[:3, :3] @ center_local + T_obj_hyp[:3, 3]
        for ai in np.argsort(half)[:2]:
            ax = T_obj_hyp[:3, :3][:, ai]
            jaw = np.array([ax[0], ax[1], 0.0])
            if np.linalg.norm(jaw) < 0.25:
                continue
            _emit(c, np.array([0.0, 0.0, -1.0]), jaw, "top_down_center", 1.1, None)
            _emit(c, np.array([-0.42 * arm_side_x, 0.25, -0.87]), jaw, "tilted_arm_side", 1.2, None)
            _emit(c, np.array([0.0, 0.45, -0.89]), jaw, "tilted_front", 1.25, None)
    specs.sort(key=lambda s: s["priority"])
    return specs


def _stage_ee_clearance_adjust(T_ee_stage: np.ndarray, table_z: float, retreat_dis: float = 0.06) -> Optional[float]:
    """Verify wrist, open-finger, and post-open retreat clearance above `table_z` for a staging EE pose.

    Returns the non-negative vertical lift padding `dz_pad <= 0.020` needed so neither wrist nor open jaws
    strike the tabletop during placement, opening, or retreat; returns `None` if unsafe.
    """
    R_ee = T_ee_stage[:3, :3]
    p_ee = T_ee_stage[:3, 3]
    if float(R_ee[2, 0]) > 0.12:  # approach pointing upward (wrist below TCP)
        return None
    wrist_local = np.array(
        [[x, sy * 0.036, sz * 0.024] for x in (0.0, 0.05) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )
    finger_local = np.array(
        [[x, sy * 0.046, sz * 0.014] for x in (0.075, 0.105, _EE_TO_TCP + 0.004) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )
    wrist_z = (R_ee @ wrist_local.T)[2] + p_ee[2]
    finger_z = (R_ee @ finger_local.T)[2] + p_ee[2]
    ret_shift = -float(retreat_dis) * float(R_ee[2, 0])
    min_wrist_z = min(float(wrist_z.min()), float(wrist_z.min()) + ret_shift)
    min_finger_z = min(float(finger_z.min()), float(finger_z.min()) + ret_shift)
    dz_pad = max(0.0, (table_z + 0.030) - min_wrist_z, (table_z + 0.012) - min_finger_z)
    if dz_pad > 0.020:
        return None
    return float(dz_pad)


def propose_reorient_handover(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    init_refs: Optional[Dict[str, Dict[str, Any]]],
    object_id: str,
    holding_arm: str,
    next_arm: str = "auto",
    target_object_id: Optional[str] = None,
    target_functional_point_id: Optional[int] = None,
    target_pose: Optional[Sequence[float]] = None,
    functional_point_id: Optional[int] = None,
    constrain: str = "align",
    max_results: int = 3,
) -> Dict[str, Any]:
    """Find an upright staging pose on the shared table that the holding arm can reach cleanly (without
    driving open fingers/wrist into the table), from which `next_arm` has an IK-feasible grasp and
    (if a final target is given) a feasible final placement."""
    if object_id not in objects:
        return {"error": f"Unknown object_id '{object_id}'."}
    holding_arm = str(holding_arm).lower()
    if holding_arm not in ("left", "right"):
        return {"error": "holding_arm must be 'left' or 'right'."}
    obj = objects[object_id]
    contacts, _ = _extract_contacts_by_identity(task_env, objects)
    if not contacts[object_id][f"{holding_arm}_gripper"]:
        return {
            "error": "propose_reorient_handover needs the object held by holding_arm. Grasp it first "
                     "(e.g. grasp_object with lift_dz) and call again.",
            "requires_held_object": True,
        }
    up_local = _up_local(init_refs, object_id)
    if up_local is None:
        up_local = np.array([0.0, 0.0, 1.0])

    final_target = None
    if target_pose is not None or target_object_id is not None:
        final_target = resolve_placement_target(
            objects,
            {"target_pose": target_pose, "target_object_id": target_object_id, "target_functional_point_id": target_functional_point_id},
        )

    opp_arm = "right" if holding_arm == "left" else "left"
    na_arg = str(next_arm).lower()
    if na_arg == "auto":
        if final_target is not None:
            d_opp = _base_horizontal_distance(task_env, opp_arm, final_target[:3]) or 9.0
            d_hold = _base_horizontal_distance(task_env, holding_arm, final_target[:3]) or 9.0
            next_arms = [opp_arm, holding_arm] if d_opp <= d_hold + 0.03 else [holding_arm, opp_arm]
        else:
            next_arms = [opp_arm, holding_arm]
    else:
        if na_arg not in ("left", "right"):
            return {"error": "next_arm must be 'left', 'right' or 'auto'."}
        next_arms = [na_arg]

    table_z = _table_z(task_env)
    tb = _tabletop_bounds(task_env)
    robot = task_env.robot
    home = 0.5 * (np.asarray(robot.left_original_pose[:3]) + np.asarray(robot.right_original_pose[:3]))
    T_now = np.asarray(obj.wrapper.get_pose().to_transformation_matrix(), dtype=np.float64)
    R_up0 = _safe_align_matrix(T_now[:3, :3] @ up_local, _WORLD_UP) @ T_now[:3, :3]
    obb_now = _compute_world_obb(obj)
    radius = float(np.max(obb_now["half_extents"])) if obb_now is not None else 0.06

    others = []
    for oid, o in objects.items():
        if oid == object_id:
            continue
        ob = _compute_world_obb(o)
        if ob is not None:
            others.append((ob["aabb_min"], ob["aabb_max"]))

    grid: List[np.ndarray] = []
    for dy in (0.13, 0.18, 0.23, 0.28, 0.33, 0.38, 0.44):
        for dx in (0.0, -0.06, 0.06, -0.12, 0.12, -0.18, 0.18):
            xy = np.array([home[0] + dx, home[1] + dy], dtype=np.float64)
            if tb is not None:
                if not (tb["min_xy"][0] + radius + 0.03 <= xy[0] <= tb["max_xy"][0] - radius - 0.03):
                    continue
                if not (tb["min_xy"][1] + radius + 0.03 <= xy[1] <= tb["max_xy"][1] - radius - 0.03):
                    continue
            if any(_aabb_min_distance(np.r_[xy - radius, -1.0], np.r_[xy + radius, 1.0], np.r_[mn[:2], -1.0], np.r_[mx[:2], 1.0]) < 0.025 for mn, mx in others):
                continue
            grid.append(xy)
    shared_mid = np.array([home[0], home[1] + 0.26], dtype=np.float64)
    cur_xy = T_now[:2, 3]
    grid.sort(key=lambda xy: 0.65 * float(np.linalg.norm(xy - cur_xy)) + 0.35 * float(np.linalg.norm(xy - shared_mid)))

    ee7 = robot.get_left_ee_pose() if holding_arm == "left" else robot.get_right_ee_pose()
    T_ee = _pose7_to_T(ee7)
    obj_in_ee = np.linalg.inv(T_ee) @ T_now
    inv_obj_in_ee = np.linalg.inv(obj_in_ee)

    stage_trials: List[Tuple[np.ndarray, float, np.ndarray, List[float], List[float]]] = []
    for xy in grid:
        if len(stage_trials) >= 56:
            break
        for yaw in (0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0):
            R_stage = _rot_about(_WORLD_UP, np.radians(yaw)) @ R_up0
            z0 = _object_rest_height(obj, R_stage, table_z)
            if z0 is None:
                z0 = float(T_now[2, 3])
            T_stage = np.eye(4)
            T_stage[:3, :3] = R_stage
            T_stage[:3, 3] = [xy[0], xy[1], z0]
            T_ee_stage = T_stage @ inv_obj_in_ee
            dz_pad = _stage_ee_clearance_adjust(T_ee_stage, table_z, retreat_dis=0.06)
            if dz_pad is None:
                continue
            if dz_pad > 0.0:
                T_stage[2, 3] += dz_pad
                T_ee_stage[2, 3] += dz_pad
            place_final = _T_to_pose7(T_ee_stage, 6)
            T_pre = T_ee_stage.copy()
            T_pre[2, 3] += 0.06
            place_pre = _T_to_pose7(T_pre, 6)
            stage_trials.append((xy, yaw, T_stage, place_pre, place_final))
            if len(stage_trials) >= 56:
                break

    pre_qs = _plan_batch_pre(task_env, holding_arm, [t[3] for t in stage_trials]) if stage_trials else []
    by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in next_arms}
    tested = len(stage_trials)
    max_cap = max(int(max_results), 1)
    for (xy, yaw, T_stage, place_pre, place_final), q_pre in zip(stage_trials, pre_qs):
        if q_pre is None:
            continue
        if len(next_arms) == 1 and len(by_arm[next_arms[0]]) >= max_cap:
            break
        if len(next_arms) == 2 and len(by_arm[next_arms[0]]) >= max_cap and len(by_arm[next_arms[1]]) >= 1:
            break
        hold_seq = plan_pose_sequence(task_env, holding_arm, [(place_final, None)], start_qpos=q_pre)
        if not hold_seq["ok"]:
            continue
        for na in next_arms:
            if na == next_arms[0] and len(by_arm[na]) >= max_cap:
                continue
            if len(next_arms) == 2 and na == next_arms[1] and len(by_arm[na]) >= max(1, max_cap - 1) and len(by_arm[next_arms[0]]) >= 1:
                continue
            found = None
            for spec in _hypothetical_grasps(obj, T_now, T_stage, na, 0.07, table_z)[:12]:
                g_seq = plan_pose_sequence(
                    task_env, na, [(spec["pre_grasp_pose_xyz_wxyz"], None), (spec["grasp_pose_xyz_wxyz"], None)]
                )
                if not g_seq["ok"]:
                    continue
                downstream = None
                if final_target is not None:
                    fp_T = None
                    if functional_point_id is not None:
                        fp_now = obj.wrapper.get_functional_point(int(functional_point_id), "matrix")
                        if fp_now is not None:
                            fp_T = T_stage @ np.linalg.inv(T_now) @ np.asarray(fp_now, dtype=np.float64)
                    geo = plan_safe_placement(
                        T_stage, fp_T, spec["grasp_pose_xyz_wxyz"], final_target, constrain=constrain,
                        pre_dis=0.06, dis=0.0, pre_dis_axis="fp" if functional_point_id is not None else "grasp",
                        up_local=up_local, arm=na,
                    )
                    downstream = False
                    for c in geo["candidates"][:5]:
                        d_seq = plan_pose_sequence(
                            task_env, na, [(c["pre_pose"], None), (c["final_pose"], None)], start_qpos=g_seq["final_qpos"]
                        )
                        if d_seq["ok"]:
                            downstream = True
                            break
                    if not downstream:
                        continue
                found = (spec, downstream)
                break
            if found is None:
                continue
            spec, downstream = found
            stage_pose = _T_to_pose7(T_stage)
            by_arm[na].append(
                {
                    "staging_target_pose": stage_pose,
                    "staging_yaw_deg": yaw,
                    "holding_arm": holding_arm,
                    "holding_place_pre_ee_pose": place_pre,
                    "holding_place_ee_pose": place_final,
                    "next_arm": na,
                    "next_grasp_label": spec["label"],
                    "next_contact_point_id": spec["contact_point_id"],
                    "next_pre_grasp_pose_xyz_wxyz": spec["pre_grasp_pose_xyz_wxyz"],
                    "next_grasp_pose_xyz_wxyz": spec["grasp_pose_xyz_wxyz"],
                    "downstream_place_reachable": downstream,
                    "suggested_steps": [
                        {"tool": "place_object", "args": {
                            "object_id": object_id, "arm": holding_arm, "target_pose": stage_pose,
                            "constrain": "align", "pre_dis": 0.06, "dis": 0.0, "pre_dis_axis": "fp",
                            "is_open": True, "retreat_dis": 0.08}},
                        *(
                            [{
                                "tool": "move_by_displacement",
                                "args": {
                                    "arm": holding_arm,
                                    "dx": -0.14 if holding_arm == "left" else 0.14,
                                    "dz": 0.06,
                                    "move_axis": "world",
                                },
                                "note": "clear the handover corridor locally if needed",
                            }]
                            if na != holding_arm
                            else []
                        ),
                        {"tool": "compute_geometry", "args": {"op": "propose_obb_grasps", "params": {
                            "object_id": object_id, "arm": na}}, "note": "re-plan the grasp on the settled object"},
                        {"tool": "grasp_object", "args": {
                            "object_id": object_id, "arm": na,
                            "pre_grasp_pose_xyz_wxyz": spec["pre_grasp_pose_xyz_wxyz"],
                            "grasp_pose_xyz_wxyz": spec["grasp_pose_xyz_wxyz"], "lift_dz": 0.06}},
                    ],
                }
            )

    results: List[Dict[str, Any]] = []
    if len(next_arms) == 1:
        results = by_arm[next_arms[0]][:max_cap]
    else:
        p_list, s_list = list(by_arm[next_arms[0]]), list(by_arm[next_arms[1]])
        while len(results) < max_cap and (p_list or s_list):
            if p_list:
                results.append(p_list.pop(0))
            if len(results) < max_cap and p_list and (len(results) < max_cap - 1 or not s_list):
                results.append(p_list.pop(0))
            if len(results) < max_cap and s_list:
                results.append(s_list.pop(0))

    return {
        "object_id": object_id,
        "holding_arm": holding_arm,
        "staging_positions_considered": len(grid),
        "staging_poses_tested": tested,
        "num_feasible": len(results),
        "candidates": results,
    }


def propose_pull_closer(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
    arm: str = "auto",
    pull_distance_m: float = 0.10,
) -> Dict[str, Any]:
    """IK-verified non-prehensile pull: hook the far side (or far rim/center at outer reach) with a closed,
    forward-pitched gripper and drag it toward the arm's shoulder so it re-enters the prehensile workspace."""
    if object_id not in objects:
        return {"error": f"Unknown object_id '{object_id}'."}
    obj = objects[object_id]
    obb = _compute_world_obb(obj)
    if obb is None:
        return {"error": f"Object '{object_id}' has no geometry."}
    table_z = _table_z(task_env)
    arms = ["left", "right"] if str(arm).lower() == "auto" else [str(arm).lower()]
    if any(a not in ("left", "right") for a in arms):
        return {"error": "arm must be 'left', 'right' or 'auto'."}
    center = obb["center_world"]
    height = float(obb["aabb_max"][2] - table_z)
    options: List[Dict[str, Any]] = []
    for a in arms:
        shoulder = _arm_shoulder_xyz(task_env, a)
        pull_dir = _unit(np.array([shoulder[0] - center[0], shoulder[1] - center[1], 0.0]))
        if pull_dir is None:
            continue
        support = float(np.sum(obb["half_extents"] * np.abs(obb["axes_world"].T @ pull_dir)))
        tcp_hook_z = table_z + float(np.clip(0.48 * height, 0.020, 0.045))
        tcp_above_z = max(float(obb["aabb_max"][2]) + 0.055, tcp_hook_z + 0.075)
        jaw_hint = np.cross(_WORLD_UP, pull_dir)
        d = float(pull_distance_m) * pull_dir

        trials: List[Tuple[str, float, List[float], List[float], List[float], List[float]]] = []
        for hook_mode, off in (
            ("behind_far", -(support + 0.028)),
            ("behind_tight", -(support + 0.012)),
            ("far_rim", -0.45 * support),
            ("center_hook", 0.0),
            ("near_rim", 0.45 * support),
            ("near_edge", 0.75 * support),
        ):
            xy = center[:2] + off * pull_dir[:2]
            for pitch_deg in (55.0, 65.0, 75.0, 42.0, 25.0, 0.0):
                pr = np.radians(pitch_deg)
                app = -np.sin(pr) * pull_dir - np.cos(pr) * _WORLD_UP
                R = _make_ee_frame(app, jaw_hint)
                if R is None:
                    continue
                q = _mat_to_quat_wxyz(R)
                tcp_above = np.array([xy[0], xy[1], tcp_above_z], dtype=np.float64)
                tcp_hook = np.array([xy[0], xy[1], tcp_hook_z], dtype=np.float64)
                above_ee = tcp_above - _EE_TO_TCP * R[:, 0]
                hook_ee = tcp_hook - _EE_TO_TCP * R[:, 0]
                if float(hook_ee[2]) < table_z + 0.035 or float(above_ee[2]) < table_z + 0.045:
                    continue
                pulled_ee = hook_ee + d
                lifted_ee = pulled_ee + np.array([0.0, 0.0, 0.08], dtype=np.float64)
                trials.append((
                    hook_mode, pitch_deg,
                    [round(float(v), 5) for v in above_ee] + q,
                    [round(float(v), 5) for v in hook_ee] + q,
                    [round(float(v), 5) for v in pulled_ee] + q,
                    [round(float(v), 5) for v in lifted_ee] + q,
                ))

        chosen = None
        first_fail = None
        pre_qs = _plan_batch_pre(task_env, a, [t[2] for t in trials]) if trials else []
        for (hook_mode, pitch_deg, above_p, hook_p, pulled_p, lifted_p), q_above in zip(trials, pre_qs):
            if q_above is None:
                if first_fail is None:
                    s0 = plan_pose_sequence(task_env, a, [(above_p, None)])
                    first_fail = ("above_behind", s0.get("solver_status"), above_p, hook_p, hook_mode, pitch_deg)
                continue
            seq = plan_pose_sequence(task_env, a, [(hook_p, None), (pulled_p, None), (lifted_p, None)], start_qpos=q_above)
            if seq["ok"]:
                chosen = (hook_mode, pitch_deg, above_p, hook_p, pulled_p, lifted_p)
                break
            if first_fail is None:
                step_lbl = ["hook", "pull", "lift"][min(int(seq["failed_step"] or 0), 2)]
                first_fail = (step_lbl, seq.get("solver_status"), above_p, hook_p, hook_mode, pitch_deg)

        if chosen is not None:
            hook_mode, pitch_deg, above_p, hook_p, pulled_p, lifted_p = chosen
            entry: Dict[str, Any] = {
                "arm": a,
                "feasible": True,
                "hook_mode": hook_mode,
                "wrist_pitch_deg": pitch_deg,
                "base_horizontal_distance_m": _base_horizontal_distance(task_env, a, center),
                "pull_direction_xy": [round(float(v), 4) for v in pull_dir[:2]],
                "above_behind_pose": above_p,
                "hook_pose": hook_p,
                "pull_displacement_xyz": [round(float(d[0]), 4), round(float(d[1]), 4), 0.0],
                "suggested_steps": [
                    {"tool": "set_gripper", "args": {"arm": a, "target_pos": 0.0}},
                    {"tool": "move_to_pose", "args": {"arm": a, "target_pose": above_p}},
                    {"tool": "move_to_pose", "args": {"arm": a, "target_pose": hook_p}},
                    {"tool": "move_by_displacement", "args": {"arm": a, "dx": round(float(d[0]), 4), "dy": round(float(d[1]), 4), "dz": 0.0}},
                    {"tool": "move_by_displacement", "args": {"arm": a, "dz": 0.08}},
                ],
            }
        else:
            step_lbl, st, above_p, hook_p, hook_mode, pitch_deg = first_fail or ("above_behind", "IK_FAIL", [0.0] * 7, [0.0] * 7, "behind_far", 55.0)
            entry = {
                "arm": a,
                "feasible": False,
                "hook_mode": hook_mode,
                "wrist_pitch_deg": pitch_deg,
                "base_horizontal_distance_m": _base_horizontal_distance(task_env, a, center),
                "pull_direction_xy": [round(float(v), 4) for v in pull_dir[:2]],
                "above_behind_pose": above_p,
                "hook_pose": hook_p,
                "pull_displacement_xyz": [round(float(d[0]), 4), round(float(d[1]), 4), 0.0],
                "failed_step": step_lbl,
                "solver_status": st,
            }
        options.append(entry)
    options.sort(key=lambda e: (not e["feasible"], e.get("base_horizontal_distance_m") or 9.0))
    return {
        "object_id": object_id,
        "num_feasible": sum(1 for e in options if e["feasible"]),
        "candidates": options,
        "note": "Re-run propose_obb_grasps after pulling; then grasp with lift_dz.",
    }


# ----------------------------------------------------------------------------------------------
# compute_geometry entry point
# ----------------------------------------------------------------------------------------------


def compute_geometry(
    op: str,
    params: Dict[str, Any],
    task_env: Any = None,
    objects: Optional[Dict[str, DiscoveredObject]] = None,
    init_refs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Generic 3D geometry & kinematics calculator so VLM Agents never hand-compute quaternions."""
    params = params or {}
    try:
        if op == "vector_and_distance":
            p1 = np.asarray(params["p1"][:3], dtype=np.float64)
            p2 = np.asarray(params["p2"][:3], dtype=np.float64)
            delta = p2 - p1
            dist = float(np.linalg.norm(delta))
            xy_dist = float(np.linalg.norm(delta[:2]))
            unit = (delta / dist).tolist() if dist > 1e-9 else [0.0, 0.0, 0.0]
            return {
                "delta": [round(float(v), 5) for v in delta],
                "distance": round(dist, 5),
                "xy_distance": round(xy_dist, 5),
                "unit_vec": [round(float(v), 5) for v in unit],
            }

        if op == "offset_pose":
            pose = np.asarray(params["pose"], dtype=np.float64)
            offset = np.asarray(params["offset"], dtype=np.float64)
            frame = str(params.get("frame", "world")).lower()
            p = pose[:3].copy()
            q = pose[3:7].copy()
            if frame == "local":
                R = _quat_wxyz_to_mat(q)
                p = p + R @ offset
            else:
                p = p + offset
            return {"pose_xyz_wxyz": [round(float(v), 5) for v in p] + [round(float(v), 6) for v in q]}

        if op == "rotate_pose":
            pose = np.asarray(params["pose"], dtype=np.float64)
            axis = np.asarray(params["axis"], dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            if norm < 1e-9:
                return {"error": "Zero rotation axis."}
            axis = axis / norm
            angle_rad = np.radians(float(params["angle_deg"]))
            frame = str(params.get("frame", "world")).lower()
            R_curr = _quat_wxyz_to_mat(pose[3:7])
            R_delta = np.asarray(t3d.axangles.axangle2mat(axis, angle_rad), dtype=np.float64)
            R_new = (R_curr @ R_delta) if frame == "local" else (R_delta @ R_curr)
            return {"pose_xyz_wxyz": [round(float(v), 5) for v in pose[:3]] + _mat_to_quat_wxyz(R_new)}

        if op == "midpoint_pose":
            p1 = np.asarray(params["p1"], dtype=np.float64)
            p2 = np.asarray(params["p2"], dtype=np.float64)
            mid_p = 0.5 * (p1[:3] + p2[:3])
            q = p1[3:7].tolist() if len(p1) >= 7 else [1.0, 0.0, 0.0, 0.0]
            return {"pose_xyz_wxyz": [round(float(v), 5) for v in mid_p] + [round(float(v), 6) for v in q]}

        if op == "align_ee_for_object_target":
            if task_env is None or objects is None:
                return {"error": "align_ee_for_object_target requires active simulator context."}
            oid = str(params["object_id"])
            if oid not in objects:
                return {"error": f"Unknown object_id '{oid}'."}
            arm_name = str(params.get("arm", "")).lower()
            if arm_name not in ("left", "right"):
                return {"error": "arm must be left or right"}
            contacts, _ = _extract_contacts_by_identity(task_env, objects)
            if not contacts[oid][f"{arm_name}_gripper"]:
                return {
                    "error": "Placement preview requires the live transform between the selected gripper and the object. No gripper contact is present.",
                    "requires_held_object": True,
                    "object_id": oid,
                    "arm": arm_name,
                    "reachable": False,
                }
            target_pose = resolve_placement_target(objects, params)
            fp_id = params.get("functional_point_id", None)
            if fp_id is not None:
                fp_id = int(fp_id)
            constrain = str(params.get("constrain", "auto"))
            pre_dis = float(params.get("pre_dis", 0.0))
            dis = float(params.get("dis", 0.0))
            retreat_dis = max(0.0, float(params.get("retreat_dis", 0.0) or 0.0))
            pre_dis_axis = params.get("pre_dis_axis", "fp" if fp_id is not None else "grasp")
            res = compute_safe_place_poses(
                task_env, objects, init_refs, oid, arm_name, target_pose, constrain=constrain,
                functional_point_id=fp_id, pre_dis=pre_dis, dis=dis, pre_dis_axis=pre_dis_axis,
                retreat_dis=retreat_dis,
            )
            reachable = bool(res.get("feasible"))
            dists = {a: _base_horizontal_distance(task_env, a, target_pose[:3]) for a in ("left", "right")}
            other = "right" if arm_name == "left" else "left"
            recommended = arm_name
            if not reachable and dists.get(other) is not None and dists.get(arm_name) is not None and dists[other] < dists[arm_name]:
                recommended = other
            out = {
                "pre_ee_pose_xyz_wxyz": [round(float(v), 5) for v in res["pre_pose"]],
                "ee_pose_xyz_wxyz": [round(float(v), 5) for v in res["final_pose"]],
                "object_target_pose_xyz_wxyz": [round(float(v), 6) for v in target_pose],
                "placed_object_pose_xyz_wxyz": res.get("object_pose"),
                "pre_functional_point_xyz": res.get("pre_functional_point_xyz"),
                "placed_functional_point_xyz": res.get("functional_point_xyz"),
                "effective_retreat_dis": res.get("effective_retreat_dis"),
                "reachable": reachable,
                "offset_deg": res.get("offset_deg"),
                "placement_mode": res.get("mode"),
                "orientation_autocorrected": res.get("orientation_autocorrected"),
                "base_horizontal_distance_m": _base_horizontal_distance(task_env, arm_name, res["final_pose"][:3]),
                "needs_reorient_or_handover": not reachable,
                "recommended_arm": recommended,
            }
            if res.get("retreat_fallback"):
                out["retreat_fallback"] = True
            if not reachable:
                out["solver_status"] = res.get("solver_status") or res.get("planner_status")
                out["failed_step"] = res.get("failed_step")
            return out

        if op == "preview_grasp_candidates":
            if task_env is None or objects is None:
                return {"error": "preview_grasp_candidates requires active simulator context."}
            oid = str(params["object_id"])
            if oid not in objects:
                return {"error": f"Unknown object_id '{oid}'."}
            from envs.utils import ArmTag

            arm_name = str(params.get("arm", "")).lower()
            if arm_name not in ("left", "right"):
                return {"error": "arm must be left or right"}
            arm = ArmTag(arm_name)
            pre_dis = float(params.get("pre_grasp_dis", 0.06))
            wrapper = objects[oid].wrapper
            n_cp = _count_points(wrapper, "contact")
            table_z = _table_z(task_env)
            cands: List[Dict[str, Any]] = []
            prev_flag = bool(task_env.plan_success)
            task_env.plan_success = True
            try:
                for i in range(n_cp):
                    entry: Dict[str, Any] = {"contact_point_id": i}
                    try:
                        pose = task_env.get_grasp_pose(wrapper, arm_tag=arm, contact_point_id=i, pre_dis=pre_dis)
                    except Exception:
                        pose = None
                    if pose is None or len(pose) != 7 or float(pose[0]) == -1.0 and float(pose[3]) == -1.0:
                        native = native_grasp_plan(task_env, objects, oid, arm_name, pre_dis, 0.0, i)
                        if native.get("ok"):
                            entry.update(
                                reachable=True,
                                pre_grasp_pose_xyz_wxyz=[round(float(v), 5) for v in native["pre_grasp_pose"]],
                                grasp_pose_xyz_wxyz=[round(float(v), 5) for v in native["grasp_pose"]],
                                constrained_approach=native["constrained"],
                                note="RoboTwin's single-roll frame is infeasible; the 180-degree jaw roll or an alternative wrist rotation is used.",
                            )
                        else:
                            entry.update(reachable=False, pre_grasp_pose_xyz_wxyz=None, failure_reason=native.get("reason", "no_ik_for_pre_grasp"))
                        cands.append(entry)
                        continue
                    pre = [float(v) for v in pose]
                    R = _quat_wxyz_to_mat(pre[3:7])
                    grasp = (np.asarray(pre[:3]) + pre_dis * R[:, 0]).tolist() + pre[3:7]
                    tcp_z = float(grasp[2] + _EE_TO_TCP * R[2, 0])
                    entry["pre_grasp_pose_xyz_wxyz"] = [round(float(v), 5) for v in pre]
                    entry["grasp_pose_xyz_wxyz"] = [round(float(v), 5) for v in grasp]
                    entry["base_horizontal_distance_m"] = _base_horizontal_distance(task_env, arm_name, grasp[:3])
                    if tcp_z < table_z + 0.008 or grasp[2] < table_z + 0.02:
                        entry.update(reachable=False, failure_reason="grasp_pose_below_table")
                    else:
                        seq = plan_pose_sequence(task_env, arm_name, [(pre, None), (grasp, [1, 1, 1, 0, 0, 0])])
                        if seq["ok"]:
                            entry.update(reachable=True, constrained_approach=True)
                        else:
                            seq2 = plan_pose_sequence(task_env, arm_name, [(pre, None), (grasp, None)])
                            if seq2["ok"]:
                                entry.update(reachable=True, constrained_approach=False)
                            else:
                                entry.update(
                                    reachable=False,
                                    failure_reason="pre_grasp_unreachable" if seq2["failed_step"] == 0 else "grasp_unreachable_from_pre_grasp",
                                    solver_status=seq["solver_status"] or seq2["solver_status"],
                                )
                    cands.append(entry)
            finally:
                task_env.plan_success = prev_flag
            return {"object_id": oid, "arm": str(arm), "candidates": cands}

        if op == "propose_obb_grasps":
            if task_env is None or objects is None:
                return {"error": "propose_obb_grasps requires active simulator context."}
            oid = str(params["object_id"])
            arm_str = str(params.get("arm", "auto"))
            pre_dis = float(params.get("pre_grasp_dis", 0.07))
            max_cands = int(params.get("max_candidates", 12))
            return propose_obb_grasps(
                task_env=task_env,
                objects=objects,
                object_id=oid,
                arm=arm_str,
                pre_grasp_dis=pre_dis,
                max_candidates=max_cands,
                check_ik=True,
                init_refs=init_refs,
            )

        if op == "propose_reorient_handover":
            if task_env is None or objects is None:
                return {"error": "propose_reorient_handover requires active simulator context."}
            return propose_reorient_handover(
                task_env, objects, init_refs,
                object_id=str(params["object_id"]),
                holding_arm=str(params.get("holding_arm", params.get("arm", ""))),
                next_arm=str(params.get("next_arm", "auto")),
                target_object_id=params.get("target_object_id"),
                target_functional_point_id=params.get("target_functional_point_id"),
                target_pose=params.get("target_pose"),
                functional_point_id=params.get("functional_point_id"),
                constrain=str(params.get("constrain", "align")),
                max_results=int(params.get("max_results", 3)),
            )

        if op == "propose_pull_closer":
            if task_env is None or objects is None:
                return {"error": "propose_pull_closer requires active simulator context."}
            return propose_pull_closer(
                task_env, objects,
                object_id=str(params["object_id"]),
                arm=str(params.get("arm", "auto")),
                pull_distance_m=float(params.get("pull_distance_m", 0.10)),
            )

        if op == "euler_to_quat":
            rpy_deg = [float(v) for v in params["rpy_deg"]]
            q = t3d.euler.euler2quat(*[np.radians(a) for a in rpy_deg], axes="sxyz")
            return {"quat_wxyz": [round(float(v), 6) for v in q]}

        if op == "quat_to_euler":
            q = [float(v) for v in (params.get("quat_wxyz") if params.get("quat_wxyz") is not None else params["quat"])]
            rpy = t3d.euler.quat2euler(q, axes="sxyz")
            return {"rpy_deg": [round(float(np.degrees(a)), 2) for a in rpy]}

        return {
            "error": (
                f"Unknown geometry op '{op}'. Supported ops: vector_and_distance, offset_pose, "
                "rotate_pose, midpoint_pose, align_ee_for_object_target, preview_grasp_candidates, "
                "propose_obb_grasps, propose_reorient_handover, propose_pull_closer, euler_to_quat, quat_to_euler."
            )
        }
    except Exception as exc:
        return {"error": f"compute_geometry({op}) failed: {type(exc).__name__}: {exc}"}
