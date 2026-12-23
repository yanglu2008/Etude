"""Physical checks shared by exploration and independent replay."""

from __future__ import annotations

from typing import Any

import numpy as np

from .scene_introspect import _compute_world_obb, _extract_contacts_by_identity

RAW_MOVES = frozenset({"move_to_pose", "move_by_displacement", "back_to_origin"})
SAMPLED_MOVES = RAW_MOVES | {"grasp_object", "place_object"}


def object_motion_state(env: Any, objects: dict, arm: str) -> dict:
    contacts, _ = _extract_contacts_by_identity(env, objects)
    poses = {oid: obj.wrapper.get_pose() for oid, obj in objects.items()}
    return {
        "gripper_open": bool(getattr(env.robot, f"is_{arm}_gripper_open")()),
        "objects": {
            oid: {
                "xyz": np.asarray(pose.p, dtype=float).tolist(),
                "quat": np.asarray(pose.q, dtype=float).tolist(),
                **contacts[oid],
            }
            for oid, pose in poses.items()
        },
    }


def object_grasp_scale(obj: Any) -> float | None:
    """Characteristic width of the object, measured from its bounding box."""
    obb = _compute_world_obb(obj)
    if obb is None:
        return None
    extents = [float(value) for value in obb["full_extents"] if np.isfinite(value) and value > 0]
    return min(extents) if extents else None


def pose_displacement(initial: dict, observed: dict, radius: float) -> float:
    """Measure movement at the origin and at radius from it, including in-place rotation."""
    translation = np.linalg.norm(np.asarray(observed["xyz"]) - initial["xyz"])
    if radius == 0 or "quat" not in initial or "quat" not in observed:
        return float(translation)
    dot = np.clip(np.dot(initial["quat"], observed["quat"]), -1.0, 1.0)
    rotation_displacement = 2.0 * radius * np.sqrt(1.0 - dot * dot)
    return float(max(translation, rotation_displacement))


def inspect_primitive_quality(
    tool: str,
    args: dict,
    arm: str,
    before: dict,
    phases: list[dict],
    objects: dict,
    previous_placement: dict | None,
) -> list[dict]:
    """Detect disrupted grasps and uncontrolled releases using observed motion."""
    if not phases:
        return []
    failures: list[dict] = []
    hand, other = (f"{arm}_gripper", "left_gripper" if arm == "right" else "right_gripper")
    start, end = before["objects"], phases[-1]["state"]["objects"]
    oid = args.get("object_id")

    if tool == "grasp_object" and oid in objects:
        close_idx = max((i for i, row in enumerate(phases) if row["action"] == "gripper"), default=-1)
        if close_idx < 0:
            return [{"code": "empty_grasp", "object_id": oid}]
        if not phases[close_idx]["state"]["objects"][oid][hand]:
            failures.append({"code": "empty_grasp", "object_id": oid})
        scale = object_grasp_scale(objects[oid])
        if scale is not None:
            for phase, samples, limit, radius in (
                ("approach", [row for row in phases[:close_idx] if not row.get("closing")], 0.35, scale / 2),
                ("close", [phases[close_idx]], 0.65, 0),
            ):
                moved = max(
                    (pose_displacement(start[oid], row["state"]["objects"][oid], radius) for row in samples),
                    default=0.0,
                )
                if moved > limit * scale:
                    failures.append({
                        "code": "object_displaced_during_grasp", "object_id": oid, "phase": phase,
                        "displacement_m": round(float(moved), 4), "object_width_m": round(scale, 4),
                    })
                    break
        if args.get("lift_after_grasp"):
            closed = phases[close_idx]["state"]["objects"][oid]
            rise = end[oid]["xyz"][2] - closed["xyz"][2]
            if not end[oid][hand] or end[oid]["table"] or rise <= 0:
                failures.append({
                    "code": "pickup_not_verified", "object_id": oid, "rise_m": round(rise, 4),
                    "gripper_contact": end[oid][hand], "on_table": end[oid]["table"],
                })
        return failures

    release = (tool == "set_gripper" and args.get("target_pos") == 1.0) or (
        tool == "place_object" and (args.get("is_open", True) or args.get("support_surface") == "table")
    )
    release_samples = [row for row in phases if row["action"] != "sample"]
    at_release = release_samples[-2]["state"]["objects"] if release and len(release_samples) >= 2 else start
    if tool == "place_object" and oid in start and not start[oid][hand]:
        failures.append({"code": "placement_without_object", "object_id": oid})

    for oid, initial in start.items():
        observed = end[oid]
        if tool in RAW_MOVES or tool == "place_object":
            samples = [row["state"]["objects"][oid] for row in phases if not row.get("releasing")]
            initially_held = initial[hand] and not before["gripper_open"]
            if not initially_held and not initial[other] and any(sample[hand] for sample in samples):
                width = object_grasp_scale(objects[oid])
                displacement = max(pose_displacement(initial, sample, width / 2) for sample in samples) if width else 0
                if width and displacement > width * 0.35:
                    failures.append({
                        "code": "uncontrolled_object_motion", "object_id": oid,
                        "displacement_m": round(float(displacement), 4), "object_width_m": round(width, 4),
                    })
            if initial[hand] and not initial["table"] and not before["gripper_open"] and any(
                sample["table"] and not sample[hand] and not sample[other] for sample in samples
            ):
                failures.append({"code": "intermediate_drop_to_table", "object_id": oid})
        if before["gripper_open"] or not initial[hand]:
            continue
        holding_check = at_release[oid] if release else observed
        if not holding_check[hand] and not holding_check[other]:
            failures.append({"code": "lost_grasp_during_motion", "object_id": oid, "end_on_table": observed["table"]})
        if not release:
            continue
        placement = args if tool == "place_object" else (previous_placement or {})
        destination = placement.get("target_object_id") if placement.get("object_id") == oid else None
        width = object_grasp_scale(objects[oid])
        release_state = at_release[oid]
        fall = release_state["xyz"][2] - observed["xyz"][2]
        if placement.get("support_surface") == "table" and (not release_state["table"] or not observed["table"]):
            failures.append({"code": "table_contact_missing_at_release", "object_id": oid})
        elif width is not None and not release_state["table"] and observed["table"] and fall > width * 0.35:
            failures.append({"code": "uncontrolled_drop_to_table", "object_id": oid, "fall_m": round(fall, 4)})
        elif destination is not None and destination not in observed["other_objects"] and not observed[other]:
            failures.append({
                "code": "release_missed_destination", "object_id": oid, "destination": destination,
                "end_on_table": observed["table"],
            })
        elif not observed["table"] and not observed["other_objects"] and not observed[other]:
            failures.append({"code": "release_without_support", "object_id": oid})
    return failures


def preceding_placement(entries: list, arm: str) -> dict | None:
    for entry in reversed(entries):
        if entry.args.get("arm") != arm:
            continue
        if entry.tool_name == "place_object":
            return entry.args if not entry.args.get("is_open", True) else None
        if entry.tool_name in {"grasp_object", "set_gripper"}:
            return None
    return None


def pending_release(entries: list, scene: dict) -> dict | None:
    """A placement is complete once the fingers detach and the destination supports it."""
    last_placement = next((entry for entry in reversed(entries) if entry.tool_name == "place_object"), None)
    if last_placement is None:
        return None
    arm = last_placement.args["arm"]
    oid = last_placement.args["object_id"]
    if any(
        entry.step_idx > last_placement.step_idx and entry.tool_name == "grasp_object" and entry.args.get("object_id") == oid
        for entry in entries
    ):
        return None
    hand = scene["robot"][arm]
    contacts = scene["objects"][oid]["contacts"]
    touching = [side for side in ("left", "right") if contacts[f"{side}_gripper"]]
    destination = last_placement.args.get("target_object_id")
    info = {"object_id": oid, "arm": arm, "step": last_placement.step_idx}
    if touching:
        return {**info, "touching_arms": touching, "gripper_open": hand["is_open"], "reason": "gripper_contact"}
    if destination and destination not in contacts["other_objects"]:
        return {**info, "destination": destination, "reason": "missing_destination_contact"}
    if last_placement.args.get("support_surface") == "table" and not contacts["table"]:
        return {**info, "reason": "missing_table_contact"}
    return None
