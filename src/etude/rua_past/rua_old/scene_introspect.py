"""100% Task-Agnostic Privileged Scene Introspection and Generic 3D Geometry Utilities.

Discovers all interactive objects dynamically from `vars(task_env)` without any task-specific names,
reads real-time 6-DoF poses, world bboxes, contact/functional/target points + `model_data*.json`
semantic descriptions, physical contacts (by entity identity), and provides exact 3D math helpers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import transforms3d as t3d

from etude.sim.scene_objects import DiscoveredObject, discover_scene_objects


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


def plan_pose_chain(
    robot: Any, arm: str, poses: Sequence[Sequence[float]], qpos: Optional[np.ndarray] = None,
) -> List[dict]:
    """Plan each segment from the simulated joint state the preceding segment would reach."""
    plan = getattr(robot, f"{arm}_plan_path")
    entity = getattr(robot, f"{arm}_entity")
    joints = [joint.get_name() for joint in entity.get_active_joints()]
    indices = [joints.index(name) for name in getattr(robot, f"{arm}_arm_joints_name")]
    qpos = np.asarray(entity.get_qpos() if qpos is None else qpos).copy()
    plans = []
    for pose in poses:
        result = plan(pose, last_qpos=qpos.tolist())
        plans.append(result)
        if result.get("status") != "Success":
            break
        qpos[indices] = result["position"][-1]
    return plans


def aligned_gripper_poses(
    contact_pose: Sequence[float], source_point: Sequence[float], target_point: Sequence[float], offsets: Sequence[float],
) -> List[List[float]]:
    """Project an aligned functional placement through a hypothesized rigid grasp."""
    source_rotation = _quat_wxyz_to_mat(source_point[3:])
    target_rotation = _quat_wxyz_to_mat(target_point[3:])
    rotation = target_rotation @ source_rotation.T
    grasp_delta = np.asarray(contact_pose[:3]) - source_point[:3]
    ee_xyz = np.asarray(target_point[:3]) + rotation @ grasp_delta
    ee_quat = _mat_to_quat_wxyz(rotation @ _quat_wxyz_to_mat(contact_pose[3:]))
    return [(ee_xyz - offset * target_rotation[:, 2]).tolist() + ee_quat for offset in offsets]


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
    return pose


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


def _compute_world_obb(obj: DiscoveredObject) -> Optional[Dict[str, Any]]:
    """Compute exact real-time world-frame Oriented Bounding Box (OBB) and AABB for any RoboTwin actor."""
    pose = obj.wrapper.get_pose()
    T = pose.to_transformation_matrix()
    R = np.asarray(T[:3, :3], dtype=np.float64)
    t = np.asarray(T[:3, 3], dtype=np.float64)
    cfg = getattr(obj.wrapper, "config", None) or {}
    extents = cfg.get("extents")
    scale = cfg.get("scale", [1.0, 1.0, 1.0])
    if extents is None:
        return None
    ext_arr = np.asarray(extents, dtype=np.float64)
    sc_arr = np.asarray(scale, dtype=np.float64)
    if sc_arr.ndim == 0:
        sc_arr = np.full(3, float(sc_arr))
    if obj.model_name == "box" and np.allclose(ext_arr, sc_arr):
        half_ext = ext_arr
    else:
        half_ext = (ext_arr * sc_arr) / 2.0
    center_local = np.asarray(cfg.get("center", [0.0, 0.0, 0.0]), dtype=np.float64) * sc_arr
    center_world = R @ center_local + t
    corners_local = (
        np.array(
            [
                [-1, -1, -1],
                [-1, -1, 1],
                [-1, 1, -1],
                [-1, 1, 1],
                [1, -1, -1],
                [1, -1, 1],
                [1, 1, -1],
                [1, 1, 1],
            ],
            dtype=np.float64,
        )
        * half_ext
        + center_local
    )
    corners_world = (R @ corners_local.T).T + t
    bmin = corners_world.min(axis=0)
    bmax = corners_world.max(axis=0)
    return {
        "center_world": center_world,
        "axes_world": R,  # columns are OBB unit axes in world frame
        "half_extents": half_ext,
        "full_extents": 2.0 * half_ext,
        "aabb_min": bmin,
        "aabb_max": bmax,
        "aabb_size": bmax - bmin,
    }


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


def collision_grasp_sites(
    task_env: Any, obj: DiscoveredObject, box: dict, approaches: Sequence[np.ndarray], jaw_axes: Sequence[np.ndarray],
) -> list[tuple]:
    """Find opposing contact surfaces on the live collision geometry."""
    physics = getattr(task_env.scene, "physx_system", None)
    if physics is None or not hasattr(physics, "raycast"):
        return []
    center, axes, half = box["center_world"], box["axes_world"], box["half_extents"]
    ray_length = float(2.0 * np.linalg.norm(half))
    if ray_length == 0:
        return []
    sites = []
    for approach in approaches:
        for hint in jaw_axes:
            frame = _make_ee_frame(approach, hint)
            if frame is None:
                continue
            forward, jaw, lateral = frame.T
            ranges = np.abs(frame.T @ axes) @ half
            for along in (-0.65, 0.0, 0.65):
                for across in (-0.65, 0.0, 0.65):
                    probe = center + along * ranges[0] * forward + across * ranges[2] * lateral
                    hits = [physics.raycast(probe + sign * ray_length * jaw, -sign * jaw, 2 * ray_length) for sign in (-1, 1)]
                    if any(hit is None or hit.component is None or id(hit.component.entity) not in obj.entity_ids for hit in hits):
                        continue
                    a, b = hits
                    normal_alignment = (np.dot(a.normal, -jaw) + np.dot(b.normal, jaw)) / 2.0
                    if normal_alignment <= 0.0:
                        continue
                    span = float(np.linalg.norm(a.position - b.position))
                    site = (a.position + b.position) / 2.0
                    score = 1.0 - normal_alignment + span / ray_length
                    sites.append((score, site, forward, jaw, a.position, b.position))
    return sorted(sites, key=lambda site: site[0])


def propose_obb_grasps(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
    object_id: str,
    arm: str,
    pre_grasp_dis: float = 0.07,
    max_candidates: int = 12,
    check_ik: bool = True,
    excluded_approaches: Optional[set] = None,
    placement_goal: Optional[Dict[str, Any]] = None,
    sample_collision_surfaces: bool = False,
) -> Dict[str, Any]:
    """100% task-agnostic OBB top-down / tilted / edge / side 6-DoF grasp generator with cuRobo IK verification."""
    if object_id not in objects:
        return {"error": f"Unknown object_id '{object_id}'. Valid IDs: {sorted(objects.keys())}"}
    arm_str = str(arm).lower()
    if arm_str not in ("left", "right"):
        return {"error": f"Invalid arm '{arm}'. Must be 'left' or 'right'."}

    obj = objects[object_id]
    obb = _compute_world_obb(obj)
    if obb is None:
        return {"error": f"Object '{object_id}' has no OBB/extents metadata."}
    if placement_goal:
        source_idx = int(placement_goal["functional_point_id"])
        source_point = obj.wrapper.get_functional_point(source_idx, "list")
        if source_point is None:
            return {"error": f"No functional point {source_idx} on {object_id}."}
        target_point = resolve_placement_target(objects, placement_goal)
        offsets = (float(placement_goal.get("pre_dis", 0.06)), float(placement_goal.get("dis", 0.0)))

    table_z = 0.74 + float(getattr(task_env, "table_z_bias", 0.0))
    center = obb["center_world"]
    axes = obb["axes_world"]  # 3x3
    half_ext = obb["half_extents"]
    bmin = obb["aabb_min"]
    bmax = obb["aabb_max"]

    # Collect other scene object AABBs for fast collision pre-filtering
    other_boxes: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for oid, o in objects.items():
        if oid == object_id:
            continue
        o_obb = _compute_world_obb(o)
        if o_obb is not None:
            other_boxes.append((oid, o_obb["aabb_min"], o_obb["aabb_max"]))

    ee_to_tcp = 0.12  # RoboTwin universal EE->TCP offset along EE +x
    arm_side_x = -1.0 if arm_str == "left" else 1.0  # Arm base side in world X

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

    raw_specs: List[Dict[str, Any]] = []

    def _add_candidate(
        grasp_type: str,
        tcp_pos: np.ndarray,
        approach_dir: np.ndarray,
        jaw_hint: np.ndarray,
        priority: float,
        surface_points: Optional[List[List[float]]] = None,
    ) -> None:
        R = _make_ee_frame(approach_dir, jaw_hint)
        if R is None:
            return
        x_ax = R[:, 0]
        p_tcp = np.asarray(tcp_pos, dtype=np.float64)
        p_ee_grasp = p_tcp - ee_to_tcp * x_ax
        p_ee_pre = p_tcp - (ee_to_tcp + float(pre_grasp_dis)) * x_ax

        # Table clearance hard filter (prevent slamming fingers or wrist into the tabletop)
        if p_tcp[2] < table_z + 0.010:
            return
        if p_ee_grasp[2] < table_z + 0.030 or p_ee_pre[2] < table_z + 0.035:
            return

        # Soft obstacle penalty (prefer unobstructed approaches, but still allow tight-clearance
        # grasps next to hollow/thin fixtures whose coarse AABB overlaps open air)
        near_obstacle = False
        obs_penalty = 0.0
        for _, ob_min, ob_max in other_boxes:
            if _point_in_inflated_aabb(p_ee_grasp, ob_min, ob_max, margin=0.015):
                near_obstacle = True
                obs_penalty += 2.5
            if _point_in_inflated_aabb(p_ee_pre, ob_min, ob_max, margin=0.015):
                near_obstacle = True
                obs_penalty += 2.5
            if _point_in_inflated_aabb(p_tcp, ob_min, ob_max, margin=0.005):
                near_obstacle = True
                obs_penalty += 0.5

        q_wxyz = _mat_to_quat_wxyz(R)
        raw_specs.append(
            {
                "grasp_type": grasp_type,
                "priority": float(priority) + obs_penalty,
                "near_obstacle_aabb": near_obstacle,
                "tcp_xyz": [round(float(v), 5) for v in p_tcp],
                "pre_grasp_pose_xyz_wxyz": [round(float(v), 5) for v in p_ee_pre] + q_wxyz,
                "grasp_pose_xyz_wxyz": [round(float(v), 5) for v in p_ee_grasp] + q_wxyz,
            }
        )
        if surface_points is not None:
            raw_specs[-1]["gripper_contact_pair_xyz"] = surface_points
            raw_specs[-1]["surface_opening_m"] = round(float(np.linalg.norm(np.subtract(*surface_points))), 5)

    # Seed geometrically distinct approaches at the live annotated contact sites.
    # These use ordinary two-stage moves instead of the native constrained insertion.
    for point_id in range(_count_points(obj.wrapper, "contact")):
        point = obj.wrapper.get_contact_point(point_id, "matrix")
        if point is None:
            continue
        site = point[:3, 3]
        forward, jaw = -point[:3, 1], -point[:3, 2]
        _add_candidate(f"contact_{point_id}", site, forward, jaw, 0.9)
        _add_candidate(f"contact_{point_id}_rot90", site, forward, np.cross(forward, jaw), 1.25)
        frame = _make_ee_frame(forward, jaw)
        if frame is not None:
            origin = (site - (ee_to_tcp + pre_grasp_dis) * frame[:, 0]).tolist() + _mat_to_quat_wxyz(frame)
            anchor = site.tolist() + _mat_to_quat_wxyz(point[:3, :3])
            for wrist_pose in task_env.robot.create_target_pose_list(origin, anchor, arm_str):
                rotation = _quat_wxyz_to_mat(wrist_pose[3:])
                _add_candidate(f"contact_{point_id}_wrist", site, rotation[:, 0], rotation[:, 1], 1.8)

    # 1. Top-down center grasps (aligned with OBB horizontal axes + cardinal yaw fallbacks)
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

    # 2. Tilted top-down center grasps (natural wrist approach from arm's side / robot front)
    tilt_dirs = [
        ("tilted_arm_side", np.array([-0.42 * arm_side_x, 0.25, -0.87]), 1.15),
        ("tilted_front", np.array([0.0, 0.45, -0.89]), 1.25),
        ("tilted_diag", np.array([-0.30 * arm_side_x, 0.40, -0.86]), 1.30),
    ]
    for t_lbl, app_v, pri in tilt_dirs:
        tcp = np.array([center[0], center[1], z_center_safe], dtype=np.float64)
        _add_candidate(t_lbl, tcp, app_v, horiz_axes[0][0], pri)
        if len(horiz_axes) > 1:
            _add_candidate(f"{t_lbl}_alt", tcp, app_v, horiz_axes[1][0], pri + 0.2)

    # 3. Top-down & tilted OBB rim/edge pinch grasps (works for hollow, wide, or tipped objects!)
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

    # 4. Extended-reach near-side & front-angled side grasps (critical for far-boundary objects!)
    z_side = max(float(center[2]), table_z + 0.030)
    near_y = max(float(bmin[1]) + 0.025, float(center[1]) - 0.050)
    near_pts = [
        ("center", np.array([center[0], center[1], z_side], dtype=np.float64), 0.0),
        ("near_face", np.array([pose_origin[0], min(float(pose_origin[1]), near_y), z_side], dtype=np.float64), 0.12),
    ]
    # Sample the exposed near-face flanks in addition to the center. This
    # gives the jaws outer material to pinch on hollow or sideways objects.
    for sign in (-1, 1):
        flank_x = center[0] + sign * (bmax[0] - bmin[0]) * 0.28
        flank_z = z_side + (bmax[2] - z_side) * 0.35
        near_pts.append((
            "near_flank",
            np.array([flank_x, (bmin[1] + near_y) / 2, flank_z], dtype=np.float64),
            0.14,
        ))
    side_approaches = [
        ("side_front_reach", np.array([0.0, 0.94, -0.34]), 1.40),
        ("side_front_arm_reach", np.array([-0.35 * arm_side_x, 0.88, -0.32]), 1.45),
        ("side_front_arm", np.array([-0.55 * arm_side_x, 0.72, -0.42]), 1.55),
        ("side_arm_inward", np.array([-0.88 * arm_side_x, 0.25, -0.40]), 1.65),
        ("side_arm_flat", np.array([-0.94 * arm_side_x, 0.18, -0.28]), 1.75),
    ]
    for pt_lbl, tcp, pt_pen in near_pts:
        for s_lbl, s_app, pri in side_approaches:
            horiz_jaw = np.cross(np.array([0.0, 0.0, 1.0]), s_app)
            _add_candidate(f"{s_lbl}_{pt_lbl}_hjaw", tcp, s_app, horiz_jaw, pri + pt_pen)
            _add_candidate(f"{s_lbl}_{pt_lbl}_vjaw", tcp, s_app, np.array([0.0, 0.0, 1.0]), pri + pt_pen + 0.15)
        # Also test tilted top-down on the closer robot-facing side of the object
        if pt_lbl == "near_face":
            _add_candidate("tilted_front_near", tcp, np.array([0.0, 0.58, -0.81]), horiz_axes[0][0], 1.35)
            _add_candidate("tilted_diag_near", tcp, np.array([-0.28 * arm_side_x, 0.55, -0.78]), horiz_axes[0][0], 1.38)

    if sample_collision_surfaces:
        approaches = [td_app, *(entry[1] for entry in tilt_dirs), *(entry[1] for entry in side_approaches)]
        jaw_axes = [*(entry[0] for entry in horiz_axes), np.array([0.0, 0.0, 1.0])]
        for score, site, forward, jaw, surface_a, surface_b in collision_grasp_sites(task_env, obj, obb, approaches, jaw_axes):
            _add_candidate(
                "surface_pinch", site, forward, jaw, score,
                [surface_a.astype(float).tolist(), surface_b.astype(float).tolist()],
            )

    # Deduplicate near-identical candidates
    deduped: List[Dict[str, Any]] = []
    for c in sorted(raw_specs, key=lambda x: x["priority"]):
        approach = (tuple(c["pre_grasp_pose_xyz_wxyz"]), tuple(c["grasp_pose_xyz_wxyz"]))
        if excluded_approaches and approach in excluded_approaches:
            continue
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

    if not check_ik:
        out_cands = deduped[: int(max_candidates)]
        for i, c in enumerate(out_cands):
            c["candidate_id"] = i
        return {
            "object_id": object_id,
            "arm": arm_str,
            "table_surface_z": round(table_z, 4),
            "obb_center_world": [round(float(v), 4) for v in center],
            "obb_full_extents": [round(float(v), 4) for v in obb["full_extents"]],
            "total_generated": len(deduped),
            "num_feasible": len(out_cands),
            "candidates": out_cands,
        }

    # Verify cuRobo IK & path feasibility for BOTH pre_grasp_pose and grasp_pose
    plan_multi = task_env.robot.left_plan_multi_path if arm_str == "left" else task_env.robot.right_plan_multi_path
    plan_single = task_env.robot.left_plan_path if arm_str == "left" else task_env.robot.right_plan_path
    feasible: List[Dict[str, Any]] = []
    pre_feasible_count = 0

    # Batch-check pre_grasp poses in chunks of 10 (matches cuRobo ROTATE_NUM batch size)
    batch_size = 10
    pre_ok_indices: List[int] = []
    for start in range(0, len(deduped), batch_size):
        chunk = deduped[start : start + batch_size]
        poses_batch = [c["pre_grasp_pose_xyz_wxyz"] for c in chunk]
        if len(poses_batch) == batch_size:
            res_b = plan_multi(poses_batch)
            statuses = res_b.get("status", [])
            for j, st in enumerate(statuses):
                if str(st) == "Success":
                    pre_ok_indices.append(start + j)
        else:
            for j, pose_p in enumerate(poses_batch):
                res_s = plan_single(pose_p)
                if isinstance(res_s, dict) and res_s.get("status") == "Success":
                    pre_ok_indices.append(start + j)
    pre_feasible_count = len(pre_ok_indices)

    # Seed the second move from the planned end of the first move, as execution does.
    robot = task_env.robot
    entity = getattr(robot, f"{arm_str}_entity")
    joint_names = [joint.get_name() for joint in entity.get_active_joints()]
    arm_indices = [joint_names.index(name) for name in getattr(robot, f"{arm_str}_arm_joints_name")]
    current_qpos = np.asarray(entity.get_qpos()).copy()
    # Cover different physical contact sites before trying alternate wrist rotations
    # at a site already represented in the preview.
    first_by_site = {}
    alternate_indices = []
    for idx in pre_ok_indices:
        site = tuple(deduped[idx]["tcp_xyz"])
        if site in first_by_site:
            alternate_indices.append(idx)
        else:
            first_by_site[site] = idx
    for idx in (*first_by_site.values(), *alternate_indices):
        c = deduped[idx]
        res_pre = plan_single(c["pre_grasp_pose_xyz_wxyz"])
        if res_pre.get("status") != "Success":
            continue
        pre_qpos = current_qpos.copy()
        pre_qpos[arm_indices] = res_pre["position"][-1]
        res_g = plan_single(c["grasp_pose_xyz_wxyz"], last_qpos=pre_qpos.tolist())
        if isinstance(res_g, dict) and res_g.get("status") == "Success":
            entry = dict(c)
            entry["candidate_id"] = len(feasible)
            entry["approach_path_checked"] = True
            entry["grasp_plan_waypoints"] = int(len(res_g["position"])) if "position" in res_g else None
            if placement_goal:
                poses = aligned_gripper_poses(entry["grasp_pose_xyz_wxyz"], source_point, target_point, offsets)
                grasp_qpos = pre_qpos.copy()
                grasp_qpos[arm_indices] = res_g["position"][-1]
                plans = plan_pose_chain(robot, arm_str, poses, grasp_qpos)
                entry["estimated_placement_reachable"] = len(plans) == len(poses) and plans[-1].get("status") == "Success"
            feasible.append(entry)
            probe_limit = 2 * max_candidates if placement_goal else max_candidates
            if len(feasible) >= int(probe_limit):
                break
    num_placement_reachable = 0
    if placement_goal:
        compatible = [candidate for candidate in feasible if candidate["estimated_placement_reachable"]]
        num_placement_reachable = len(compatible)
        # VLMs can call again without placement_goal to evaluate the remaining pickup-only candidates.
        if compatible:
            feasible = compatible
        feasible = feasible[:max_candidates]

    return {
        "object_id": object_id,
        "arm": arm_str,
        "table_surface_z": round(table_z, 4),
        "obb_center_world": [round(float(v), 4) for v in center],
        "obb_full_extents": [round(float(v), 4) for v in obb["full_extents"]],
        "total_generated": len(deduped),
        "pre_grasp_feasible": pre_feasible_count,
        "num_feasible": len(feasible),
        "num_estimated_placement_reachable": num_placement_reachable if placement_goal else None,
        "candidates": feasible,
    }


def _extract_contacts_by_identity(
    task_env: Any,
    objects: Dict[str, DiscoveredObject],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Query `scene.get_contacts()` using entity object identity (safe even when entity names collide)."""
    robot = task_env.robot
    left_finger_names = set(getattr(robot, "left_fix_gripper_name", []) or [])
    right_finger_names = set(getattr(robot, "right_fix_gripper_name", []) or [])
    for g in getattr(robot, "left_gripper", []) or []:
        left_finger_names.add(g[0].child_link.get_name())
    for g in getattr(robot, "right_gripper", []) or []:
        right_finger_names.add(g[0].child_link.get_name())

    ent_to_oid: Dict[int, str] = {}
    for oid, obj in objects.items():
        for eid in obj.entity_ids:
            ent_to_oid[eid] = oid

    per_obj: Dict[str, Dict[str, Any]] = {
        oid: {
            "left_gripper": False,
            "right_gripper": False,
            "left_fingers": set(),
            "right_fingers": set(),
            "table": False,
            "other_objects": set(),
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

        def _classify_partner(partner_id: int, partner_name: str, partner_oid: Optional[str]) -> Optional[str]:
            if partner_name in left_finger_names:
                return "left_gripper"
            if partner_name in right_finger_names:
                return "right_gripper"
            if partner_name == "table":
                return "table"
            if partner_oid is not None:
                return f"obj:{partner_oid}"
            return None

        for self_oid, p_id, p_name, p_oid in ((o0, id1, n1, o1), (o1, id0, n0, o0)):
            if self_oid is None:
                continue
            tag = _classify_partner(p_id, p_name, p_oid)
            if tag == "left_gripper":
                per_obj[self_oid]["left_gripper"] = True
                per_obj[self_oid]["left_fingers"].add(p_name)
                pair_labels.add(f"{self_oid} <-> left_gripper")
            elif tag == "right_gripper":
                per_obj[self_oid]["right_gripper"] = True
                per_obj[self_oid]["right_fingers"].add(p_name)
                pair_labels.add(f"{self_oid} <-> right_gripper")
            elif tag == "table":
                per_obj[self_oid]["table"] = True
                pair_labels.add(f"{self_oid} <-> table")
            elif tag is not None and tag.startswith("obj:"):
                other = tag[4:]
                if other != self_oid:
                    per_obj[self_oid]["other_objects"].add(other)
                    a, b = sorted((self_oid, other))
                    pair_labels.add(f"{a} <-> {b}")

    for oid in per_obj:
        for key in ("left_fingers", "right_fingers", "other_objects"):
            per_obj[oid][key] = sorted(per_obj[oid][key])
    return per_obj, sorted(pair_labels)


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
    summary = {
        "task_name": str(getattr(task_env, "task_name", "")),
        "table_surface_z": table_z,
        "check_success": bool(task_env.check_success()),
        "plan_success": bool(getattr(task_env, "plan_success", True)),
        "robot": {
            "left": {
                "ee_pose_xyz_wxyz": [round(float(v), 5) for v in robot.get_left_ee_pose()],
                "tcp_pose_xyz_wxyz": [round(float(v), 5) for v in robot.get_left_tcp_pose()],
                "gripper_val": round(float(robot.get_left_gripper_val()), 4),
                "is_open": bool(robot.is_left_gripper_open()),
                "is_close": bool(robot.is_left_gripper_close()),
            },
            "right": {
                "ee_pose_xyz_wxyz": [round(float(v), 5) for v in robot.get_right_ee_pose()],
                "tcp_pose_xyz_wxyz": [round(float(v), 5) for v in robot.get_right_tcp_pose()],
                "gripper_val": round(float(robot.get_right_gripper_val()), 4),
                "is_open": bool(robot.is_right_gripper_open()),
                "is_close": bool(robot.is_right_gripper_close()),
            },
        },
        "objects": obj_summaries,
        "active_contacts": contact_pairs,
    }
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
            mat = wrapper.get_point(ptype, idx, "matrix")
            if mat is None:
                continue
            mat = np.asarray(mat, dtype=np.float64)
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


def compute_geometry(
    op: str,
    params: Dict[str, Any],
    task_env: Any = None,
    objects: Optional[Dict[str, DiscoveredObject]] = None,
) -> Dict[str, Any]:
    """Generic 3D geometry & kinematics calculator so VLM Agents never hand-compute quaternions."""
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
            oid = str(params.get("object_id") or params.get("held_object_id"))
            if oid not in objects:
                return {"error": f"Unknown object_id '{oid}'."}
            from envs.utils import ArmTag

            arm_name = str(params["arm"])
            if arm_name not in ("left", "right"):
                return {"error": "arm must be left or right"}
            arm = ArmTag(arm_name)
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
            pre_dis = float(params.get("pre_dis", 0.06))
            pre_dis_axis = params.get("pre_dis_axis", "fp" if fp_id is not None else "grasp")
            poses = [
                task_env.get_place_pose(
                    objects[oid].wrapper, arm_tag=arm, target_pose=target_pose, constrain=constrain,
                    functional_point_id=fp_id, pre_dis=offset, pre_dis_axis=pre_dis_axis,
                )
                for offset in (pre_dis, float(params.get("dis", 0.0)))
            ]
            plans = plan_pose_chain(task_env.robot, arm_name, poses)
            reachable = len(plans) == len(poses) and plans[-1].get("status") == "Success"
            support_id = params.get("target_object_id")
            references = []
            if support_id in objects and pre_dis_axis == "fp":
                support = objects[support_id].wrapper
                axis = _quat_wxyz_to_mat(target_pose[3:])[:, 2]
                for index in range(_count_points(support, "target")):
                    point = support.get_target_point(index, "list")
                    if point is None:
                        continue
                    delta = np.asarray(point[:3]) - target_pose[:3]
                    projected = float(np.dot(delta, axis))
                    references.append({
                        "target_point_id": index,
                        "dis_at_projection_m": round(-projected, 5),
                        "off_axis_distance_m": round(float(np.linalg.norm(delta - projected * axis)), 5),
                    })
            return {
                "ee_pose_xyz_wxyz": _pose_to_list(poses[0]),
                "final_ee_pose_xyz_wxyz": _pose_to_list(poses[1]),
                "object_target_pose_xyz_wxyz": target_pose,
                "reachable": reachable,
                "pre_placement_status": plans[0].get("status"),
                "final_placement_status": plans[1].get("status") if len(plans) > 1 else "not_checked",
                "destination_reference_points": references,
            }

        if op == "preview_grasp_candidates":
            if task_env is None or objects is None:
                return {"error": "preview_grasp_candidates requires active simulator context."}
            oid = str(params["object_id"])
            if oid not in objects:
                return {"error": f"Unknown object_id '{oid}'."}
            from envs.utils import ArmTag

            arm = ArmTag(str(params["arm"]))
            pre_dis = float(params.get("pre_grasp_dis", 0.06))
            wrapper = objects[oid].wrapper
            n_cp = _count_points(wrapper, "contact")
            cands: List[Dict[str, Any]] = []
            prev_flag = bool(task_env.plan_success)
            task_env.plan_success = True
            try:
                for i in range(n_cp):
                    pose = task_env.get_grasp_pose(wrapper, arm_tag=arm, contact_point_id=i, pre_dis=pre_dis)
                    cands.append(
                        {
                            "contact_point_id": i,
                            "reachable": pose is not None,
                            "pre_grasp_pose_xyz_wxyz": [round(float(v), 5) for v in pose] if pose is not None else None,
                        }
                    )
            finally:
                task_env.plan_success = prev_flag
            return {"object_id": oid, "arm": str(arm), "candidates": cands}

        if op == "propose_obb_grasps":
            if task_env is None or objects is None:
                return {"error": "propose_obb_grasps requires active simulator context."}
            oid = str(params["object_id"])
            arm_str = str(params["arm"])
            pre_dis = float(params.get("pre_grasp_dis", 0.07))
            max_cands = int(params.get("max_candidates", 6))
            return propose_obb_grasps(
                task_env=task_env,
                objects=objects,
                object_id=oid,
                arm=arm_str,
                pre_grasp_dis=pre_dis,
                max_candidates=max_cands,
                check_ik=True,
                excluded_approaches=params.get("_excluded_approaches"),
                placement_goal=params.get("placement_goal"),
                sample_collision_surfaces=bool(params.get("sample_collision_surfaces")),
            )

        if op == "euler_to_quat":
            rpy_deg = [float(v) for v in params["rpy_deg"]]
            q = t3d.euler.euler2quat(*[np.radians(a) for a in rpy_deg], axes="sxyz")
            return {"quat_wxyz": [round(float(v), 6) for v in q]}

        if op == "quat_to_euler":
            q = [float(v) for v in params["quat_wxyz"]]
            rpy = t3d.euler.quat2euler(q, axes="sxyz")
            return {"rpy_deg": [round(float(np.degrees(a)), 2) for a in rpy]}

        return {
            "error": (
                f"Unknown geometry op '{op}'. Supported ops: vector_and_distance, offset_pose, "
                "rotate_pose, midpoint_pose, align_ee_for_object_target, preview_grasp_candidates, "
                "propose_obb_grasps, euler_to_quat, quat_to_euler."
            )
        }
    except Exception as exc:
        return {"error": f"compute_geometry({op}) failed: {exc}"}
