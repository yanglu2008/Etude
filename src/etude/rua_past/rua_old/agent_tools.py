"""100% Task-Agnostic Tool Schemas and System Prompt for the Privileged RUA Simulator Agent."""

from __future__ import annotations

RUA_SYSTEM_PROMPT = """You are a robotic manipulation recovery agent operating a bimanual tabletop robot inside a privileged physics simulator.

## Goal
Take over at `t_start` and find the first physically valid sequence that completes `instruction`. Complete the task before optimizing the path. The recovery can be replayed and refined after a working sequence exists.
Treat the upstream diagnosis as a hypothesis. Verify the requested goal and current placement or grasp against the task instruction and live scene.
Start from what is already true at takeover. If the instruction mentions an arm for pickup, that arm may hand the object to the other arm for placement when needed.

## Operating Principles
1. **Try, observe, adjust**:
   - Favor trying a plausible motion once the camera, live contacts, and relevant annotated points give you enough evidence. Ask for another observation or geometry calculation whenever it could change the motion you choose.
   - Reuse answers from the current checkpoint. When the scene and query are unchanged, move on to a useful new observation or a different physical trial. A failed trial gives you evidence for the next choice.
   - Inspect the actual movement, contact, and outcome after each attempt. Use a failure to choose a different contact site, approach, arm, or placement. Continue from the last valid checkpoint. A geometry preview can guide a trial. Only a physical attempt verifies what happened.
   - Use `try_motion_alternatives` to try several plausible grasps or placements for the same object. Each failed option rolls back and the tool stops at the first accepted motion. Keep the useful motions, including supported handoffs. Shorten and polish the route after the first complete result.
2. **Grasp and place with live geometry**:
   - If a gripper is already holding the target object, operate directly with that grasp (or reposition/set it down cleanly) rather than calling `grasp_object` again on the same arm.
   - Use `compute_geometry(op='propose_obb_grasps', ...)` for an unheld object when the native grasp failed, the object is tipped, or you need a different grasp for placement. Use `arm='both'` if you do not know which arm should pick it up. Every candidate includes its arm. A grasp's `grasp_contact` reports actual contact with the requested object, separately from planning success.
   - Grasp previews mark the target and the approach and jaw axes. If the fingers closed on empty space, request `sample_collision_surfaces=true` to search for opposing material surfaces. Pick an untried candidate by `grasp_candidate_id`. Set `lift_after_grasp=true` to verify a pickup. A pickup that fails during lift can be retried with a shorter lift or `lift_toward_workspace=true`. If a pre-grasp shoves the object, change the contact site or use `approach_via_above=true` to enter from above.
   - `place_object` aligns two functional points using the live grasp, and updates the final pose after the approach. Supply `target_object_id`, `target_functional_point_id`, and `functional_point_id`. Keep the contact feature required by the instruction when comparing reachable grasps and placements. Use the point descriptions to tell an entry from the seat. A negative `dis` travels beyond the entry point along the functional axis. The placement preview checks both moves and reports projections of other annotated target points. Use `require_task_success=true` for a final placement so a failed release restores the grasp.
3. **Bimanual workspace and rollback**:
   - Before switching arms or approaching a target, check whether the idle non-working arm is hovering over the target object, obstructing the approach corridor, or blocking the head-camera view. If so, retract the idle arm first using `back_to_origin` before proceeding.
   - Each arm has its own reachable workspace. When an aligned placement is unreachable with the current grasp, try `preview_table_handoff`. It proposes clear set-downs and checks both moves of the holding arm. Execute one of its `place_object_args`, retract the first arm, then choose a grip with the arm that can reach the goal. Use `align_to_table=true` in the preview if the current orientation leaves an awkward grasp. The set-down lowers until real table contact, then opens.
   - Use the measured tabletop bounds and object contacts when evaluating whether a placement or reposition would keep the object supported.
   - Planning failure, a grasp that shoves or loses the object, or release away from the intended support can roll back the whole tool. Inspect the named failure and try a different candidate or placement. Keep deliberate supported hand-offs when needed.
   - Use the labeled motion panels and per-phase object movement and contact. The restored checkpoint panel is the live state after a rollback. Keep track of the physical approach that failed and choose a materially different action when the scene is unchanged.
   - If an executed action succeeds in planning but produces an undesirable physical outcome (such as a missed grasp, collision, slip, or misaligned placement), call `rollback(to_step)` to return to a prior clean checkpoint (`0` = initial takeover state `S_0`, `k` = state after valid step `k`) so the final recorded trajectory stays direct and waste-free.
4. **Preserve the first successful recovery**:
   - `pending_release` identifies a placement that still needs physical verification. If the gripper is closed, open once the object is seated. If it is already open and fingers still touch, withdraw along the clear approach corridor and confirm that the object remains on the requested support. Exploration stops when `check_success` is true.
   - If thorough attempts confirm that the current scene state is physically or kinematically infeasible to recover, call `declare_infeasible(reason)` honestly with objective observations."""

RUA_TREE_PROMPT = """
## Trajectory tree and refinement
Your first complete recovery is kept as a candidate. After reaching it, use the remaining refinement budget to
try a shorter or smoother branch while preserving control and support. Inspect history to avoid repeating
failed moves. Check out accepted checkpoints, or use edit_trajectory to delete, insert, or replace a local
section and replan its remaining suffix. Submit an already successful node with submit_trajectory when ready.
A failed refinement leaves the first successful candidate available. The chosen branch is independently replayed.
"""

RUA_VIDEO_PROMPT = """
Motion results can include short silent videos. Use their frame order to identify when contact, slip, or a
blocked approach occurred. Use labeled still images to select grasp locations and live scene fields to verify
support and success. Review an earlier motion only when it helps choose the next physical attempt.
"""


def trajectory_tools(video: bool) -> list[dict]:
    operations = [
        ("get_trajectory_tree", "List recent path nodes, branching parents, attempts and their outcomes.",
         {"start": {"type": "integer"}, "limit": {"type": "integer"}}, []),
        ("checkout_trajectory", "Restore an accepted checkpoint without deleting any trajectory history.",
         {"node_id": {"type": "integer"}}, ["node_id"]),
        ("replay_motion_video" if video else "replay_motion",
         "Replay an earlier motion from its parent and restore the current checkpoint afterward.",
         {"node_id": {"type": "integer"}}, ["node_id"]),
        ("edit_trajectory", "Start at an ancestor, remove the requested next actions, insert the supplied motions, and replan the remaining actions toward the leaf.",
         {"anchor": {"type": "integer"}, "leaf": {"type": "integer"}, "delete": {"type": "integer"},
          "actions": {"type": "array", "items": {
              "type": "object", "properties": {"tool_name": {"type": "string"}, "args": {"type": "object"}},
              "required": ["tool_name", "args"],
          }}}, ["anchor", "leaf", "delete", "actions"]),
        ("submit_trajectory", "Select an already successful trajectory node for independent replay and export.",
         {"node_id": {"type": "integer"}}, ["node_id"]),
    ]
    return [
        {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        }}
        for name, description, properties, required in operations
    ]


RUA_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "try_motion_alternatives",
            "description": (
                "Try ordered grasp or placement options for the same object from the current checkpoint. Each option "
                "uses the corresponding primitive tool arguments and counts as one normal action. Failed options roll "
                "back. Stop after the first accepted motion. For final placement options, include require_task_success=true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string", "enum": ["grasp_object", "place_object"]},
                    "alternatives": {"type": "array", "minItems": 1, "items": {"type": "object"}},
                },
                "required": ["tool_name", "alternatives"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scene_state",
            "description": "Fetch the latest head-camera image, all discovered objects' 6-DoF poses, bboxes, up_z_vs_init, active physical contacts, both arms' EE/TCP poses & gripper states, and check_success. Read-only (does not modify physics or action budget).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_object_details",
            "description": "Inspect real-time contact, functional, and target points with their asset descriptions. A camera panel marks each annotated grasp position and its axes. Read-only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string", "description": "Object ID listed in scene_state['objects']."},
                },
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_geometry",
            "description": (
                "Exact 3D geometry & kinematics calculator. Read-only. Supported ops: "
                "'vector_and_distance' (p1, p2), "
                "'offset_pose' (pose, offset=[dx,dy,dz], frame='world'|'local'), "
                "'rotate_pose' (pose, axis=[ax,ay,az], angle_deg, frame='world'|'local'), "
                "'midpoint_pose' (p1, p2), "
                "'preview_table_handoff' (object_id, arm holding the object, align_to_table), "
                "'align_ee_for_object_target' (object_id, arm, target_pose or [target_object_id, target_functional_point_id], functional_point_id, constrain, pre_dis, dis, pre_dis_axis), "
                "'preview_grasp_candidates' (object_id, arm, pre_grasp_dis), "
                "'propose_obb_grasps' (object_id, arm='left'|'right'|'both', pre_grasp_dis=0.07, max_candidates=6, lift_distance, lift_toward_workspace, approach_via_above, sample_collision_surfaces; optional placement_goal={functional_point_id, target_object_id, target_functional_point_id, pre_dis, dis} limits the preview to grasps estimated to reach placement when any are available), "
                "'euler_to_quat' (rpy_deg), 'quat_to_euler' (quat_wxyz)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string"},
                    "params": {"type": "object", "description": "Operation-specific parameters."},
                },
                "required": ["op", "params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp_object",
            "description": "Approach and close using a contact point or grasp_candidate_id. For a supported pickup, use lift_after_grasp to verify that the object rises with the gripper. Failed grasps roll back.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "pre_grasp_dis": {"type": "number", "description": "Approach standoff distance in meters (default 0.06)."},
                    "grasp_dis": {"type": "number", "description": "Final grasp offset in meters (default 0.0)."},
                    "gripper_pos": {"type": "number", "description": "Closed gripper target in [0, 1] (default 0.0)."},
                    "grasp_candidate_id": {"type": "integer", "description": "Numeric ID from the current OBB preview for this object and arm."},
                    "lift_after_grasp": {"type": "boolean", "description": "Also lift by a distance based on the object width and verify pickup atomically."},
                    "lift_distance": {"type": "number", "description": "Optional world-up lift distance in meters for lift_after_grasp. Otherwise based on the live object width."},
                    "lift_toward_workspace": {"type": "boolean", "description": "Pull toward the tabletop interior while lifting. By default this happens when the object's box overhangs the measured tabletop."},
                    "approach_via_above": {"type": "boolean", "description": "Visit a point above the pre-grasp pose before lowering to it. Uses the measured object width for clearance."},
                    "pre_grasp_pose_xyz_wxyz": {"type": "array", "items": {"type": "number"}, "description": "World pre-grasp pose from an OBB candidate. Supply both poses."},
                    "grasp_pose_xyz_wxyz": {"type": "array", "items": {"type": "number"}, "description": "World grasp pose from the same OBB candidate."},
                    "contact_point_id": {
                        "type": ["integer", "null"],
                        "description": "Optional specific contact point index from get_object_details; omit/null to auto-select best.",
                    },
                },
                "required": ["object_id", "arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_object",
            "description": (
                "Execute native placement primitive for an object currently held by `arm`: computes the exact EE pose "
                "to align the object's origin (or `functional_point_id`) with an explicit `target_pose` or a live destination functional point, "
                "moves via `pre_dis` to `dis` along `pre_dis_axis` ('fp' for target z-axis or 'grasp'), and optionally opens gripper."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "support_surface": {"type": "string", "enum": ["table"], "description": "Lower to observed table contact and release. Use with target_xy in place of target_pose."},
                    "align_to_table": {"type": "boolean", "description": "With support_surface='table', align the object's support axis to the tabletop normal before lowering."},
                    "target_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                                  "description": "Unoccupied tabletop world X,Y for a supported set-down."},
                    "target_pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Target 7-D pose [x,y,z,qw,qx,qy,qz] (e.g. a destination functional_point pose).",
                    },
                    "target_object_id": {"type": "string", "description": "Destination object ID. Use with target_functional_point_id in place of target_pose."},
                    "target_functional_point_id": {"type": "integer", "description": "Functional point on the destination object."},
                    "functional_point_id": {
                        "type": ["integer", "null"],
                        "description": "Optional functional point index on the held object to align with target_pose.",
                    },
                    "constrain": {
                        "type": "string",
                        "enum": ["align", "free", "auto"],
                        "description": "'align' aligns the target axes; 'free' aligns the support normal while allowing yaw; 'auto' chooses alignment from the grasp.",
                    },
                    "pre_dis": {"type": "number", "description": "Pre-placement standoff distance along pre_dis_axis (m, default 0.06)."},
                    "dis": {"type": "number", "description": "Final insertion/placement offset along pre_dis_axis (m, default 0.0; negative inserts past target point)."},
                    "pre_dis_axis": {"type": "string", "enum": ["fp", "grasp"], "description": "Approach axis ('fp' uses target_pose local z-axis; 'grasp' uses gripper axis)."},
                    "is_open": {"type": "boolean", "description": "Whether to open the gripper after reaching placement pose (default true)."},
                    "require_task_success": {"type": "boolean", "description": "Use only for the final release. If check_success remains false, restore the checkpoint and report the attempted motion."},
                },
                "required": ["object_id", "arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_by_displacement",
            "description": "Translate an arm's end-effector by (dx, dy, dz) meters (and optionally change orientation quat=[qw,qx,qy,qz]). For move_axis='arm', dz moves along the gripper's local retreat axis (-x).",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "dx": {"type": "number", "default": 0.0},
                    "dy": {"type": "number", "default": 0.0},
                    "dz": {"type": "number", "default": 0.0},
                    "quat": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "Optional target orientation [qw,qx,qy,qz].",
                    },
                    "move_axis": {"type": "string", "enum": ["world", "arm"], "default": "world"},
                },
                "required": ["arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_to_pose",
            "description": "Move an arm's end-effector directly to a 7-D world pose [x,y,z,qw,qx,qy,qz] (use compute_geometry to calculate accurate poses).",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 7,
                        "maxItems": 7,
                    },
                },
                "required": ["arm", "target_pose"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_gripper",
            "description": "Open or close an arm's gripper (target_pos: 0.0 = fully closed, 1.0 = fully open).",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_pos": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["arm", "target_pos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "back_to_origin",
            "description": "Return an arm to its neutral home pose to clear the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                },
                "required": ["arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rollback",
            "description": "Instantly revert physics and prune the action stack back to checkpoint `to_step` (0 = initial takeover state S_0, k = state right after valid step k). Use whenever a prior action produced a bad physical result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to_step": {"type": "integer", "minimum": 0},
                },
                "required": ["to_step"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "declare_infeasible",
            "description": "Terminate exploration honestly if you have verified that the current scene state cannot be rescued physically/kinematically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Objective physical/kinematic explanation of why rescue is infeasible."},
                },
                "required": ["reason"],
            },
        },
    },
]
