"""100% Task-Agnostic Tool Schemas and System Prompt for the Privileged RUA Simulator Agent."""

from __future__ import annotations

RUA_SYSTEM_PROMPT = """You are a robotic manipulation recovery agent operating a bimanual tabletop robot inside a privileged physics simulator.

## Goal
Take over from an intermediate state of a failed episode (`t_start`) and complete the task specified by `instruction` until `check_success` becomes `True` (settled and with grippers clear of the objects when reported), producing a clean, direct sequence of native robot actions.
Treat the upstream diagnosis strictly as a visual-only hypothesis. Privileged `scene_state` (`up_z_vs_init`, `pose_xyz_wxyz`, `active_contacts`, `robot.*.actual_opening_m`, `grasped_objects`) is ground truth and always overrides contradicting Inspector descriptions.
In `inplace_recovery`, you take over directly from the post-failure alarm state (`t_now`); intermediate steps or specific arm names in `instruction` may already be done or altered, so prioritize stabilizing/repositioning disturbed objects and achieving the final goal configuration cleanly using whichever arm(s) can reach.

## Operating Principles
1. **Grounded Inspection & Anti-Rumination**:
   - Turn 0 already includes the live `scene_state` and head image; do not call `get_scene_state` redundantly before acting.
   - Call `get_object_details(object_id)` for relevant objects to read real-time `contact_points` / `functional_points` and their semantic descriptions.
   - Keep reasoning brief (at most 3–5 short sentences per turn). NEVER multiply 3D rotation matrices, derive quaternions, or transcribe long coordinate lists in text; use native primitives (`grasp_object`, `place_object`) or `compute_geometry` and emit a tool call promptly.
   - If an arm is already holding the target object (`grasped_objects` lists it, or the gripper is closed with bilateral pinch — note an open gripper merely touching an object is NOT a grasp), operate directly with it (or stage/set it down cleanly) rather than calling `grasp_object` again on the same arm.
   - For an unheld object, pass `lift_dz` (e.g. `0.06`–`0.10`) to `grasp_object` so pickup is verified atomically (with `verify_contact=True`, default). If native `grasp_object` fails or the object is tipped/inverted (`up_z_vs_init < 0.7`), call `compute_geometry(op='propose_obb_grasps', params={'object_id': ..., 'arm': 'auto', 'max_candidates': 12})`.
   - For an OBB grasp, copy `pre_grasp_pose_xyz_wxyz` and `grasp_pose_xyz_wxyz` (world EE poses, NOT TCP) verbatim from one candidate into `grasp_object` with that candidate's `arm` and optional `lift_dz`. Never fabricate explicit grasp poses by hand.
   - If a grasp or lift fails or slips (loses contact), rollback to **BEFORE** the grasp (not to the failed-grasp step) and try a different `grasp_type` candidate or the other arm.
   - `place_object` converts an object target into the required 3D gripper motion. When targeting a destination functional point, pass `target_object_id` and `target_functional_point_id` (plus `functional_point_id` on the held object); preview reachability first via `align_ee_for_object_target` (including `dis`, e.g. negative `dis` to slide/insert past a peg tip). For flat-support placement, pass `target_pose` at supported height, omit `functional_point_id` unless aligning a matching support normal, and use `constrain='free'` and `pre_dis_axis='grasp'`. Pass `retreat_dis` (e.g. `0.08`) with `is_open=True` so the gripper detaches cleanly after release.
   - Use `align_ee_for_object_target` only while the selected arm is actually grasping the object.
2. **In-Situ Recovery Playbook & Bimanual Hygiene**:
   - Before switching arms or approaching a target, check whether the idle arm is obstructing the approach corridor or head-camera view; if so, retract it first with `back_to_origin`.
   - Always test both arms (`arm='auto'` or checking left and right) before looping on one unreachable arm.
   - **Far-border objects**: if an object sits near the tabletop edge and grasps fail `IK_FAIL` or slip, call `compute_geometry(op='propose_pull_closer', params={'object_id': ..., 'arm': 'auto'})` to get IK-verified pull waypoints into the workspace.
   - **Tipped/inverted or wrong-arm objects**: if `place_object` or `align_ee_for_object_target` reports `needs_reorient_or_handover` or `IK_FAIL` from the current grasp, call `compute_geometry(op='propose_reorient_handover', ...)` to find an upright shared-tabletop staging pose. Set the object down (`is_open=True`, `retreat_dis=0.08`), retract the first arm with `back_to_origin`, then regrasp cleanly with `next_arm` and place to the goal.
   - Use `tabletop_bounds` and `active_contacts` to verify that placements keep objects supported.
3. **Atomic Rollback, Budget & Loop Discipline**:
   - Both `action_budget_remaining` AND `turns_remaining` (including read-only queries) are finite. Do not run more than 3–4 consecutive read-only queries without acting, switching arm/strategy, or rolling back.
   - Motion-planning failures auto-rollback. For an `ok=True` action with a bad physical outcome (slip, knock, missed grasp, misaligned placement), call `rollback(to_step)` (`0` = `S_0`, `k` = state after valid step `k`). Check `previously_tried_from_this_checkpoint` on rollback and avoid repeating discarded actions.
   - Older tool results may be compacted (`"compacted": true`) to save context; compacted means hidden, not empty.
4. **Early Stopping & Honest Termination**:
   - Exploration stops automatically once `check_success` is accepted (settled and with grippers clear when reported). If raw `check_success` is `True` while a gripper still touches the object or the scene is unsettled, open/retreat (`set_gripper(1.0)`, `move_by_displacement`, or `back_to_origin`) until clear.
   - Call `declare_infeasible(reason)` only after confirming both arms and applicable recovery paths (`propose_obb_grasps`, `propose_reorient_handover`, `propose_pull_closer`, and rollback) cannot recover the scene."""


RUA_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_scene_state",
            "description": "Fetch the latest head-camera image, all discovered objects' 6-DoF poses, bboxes, up_z_vs_init, tabletop_bounds, active physical contacts, both arms' EE/TCP poses, gripper states (gripper_val, actual_opening_m, actual_opening_norm, grasped_objects), check_success, settled_check_success, and grippers_clear_of_objects. Read-only (does not consume action budget, still counts toward turns_remaining).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_object_details",
            "description": "Inspect all real-time world-frame contact_points, functional_points, and target_points of a discovered object along with their semantic descriptions from asset metadata. Read-only.",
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
                "Exact 3D geometry & kinematics calculator. Read-only (counts toward turns_remaining). "
                "Supported ops and `params` keys: "
                "'vector_and_distance' ({p1, p2}); "
                "'offset_pose' ({pose, offset:[dx,dy,dz], frame:'world'|'local'}); "
                "'rotate_pose' ({pose, axis:[ax,ay,az], angle_deg, frame:'world'|'local'}); "
                "'midpoint_pose' ({p1, p2}); "
                "'align_ee_for_object_target' ({object_id (held), arm:'left'|'right', target_pose OR target_object_id+target_functional_point_id, functional_point_id, constrain:'align'|'free'|'auto', pre_dis:0.0, dis:0.0, pre_dis_axis:'fp'|'grasp'} — 2-step pre_dis->dis IK check returning pre_ee_pose_xyz_wxyz, ee_pose_xyz_wxyz, placed_functional_point_xyz, reachable, solver_status, base_horizontal_distance_m, needs_reorient_or_handover, recommended_arm); "
                "'preview_grasp_candidates' ({object_id, arm:'left'|'right', pre_grasp_dis:0.06}); "
                "'propose_obb_grasps' ({object_id, arm:'left'|'right'|'auto', pre_grasp_dis:0.07, max_candidates:12} — returns diverse IK-verified top-down/tilted/edge/wall/side world EE poses (NOT TCP) with arm, grasp_type, jaw_span_m, tcp_to_obb_center_m); "
                "'propose_reorient_handover' ({object_id, holding_arm:'left'|'right', next_arm:'auto'|'left'|'right', target_object_id, target_functional_point_id, target_pose, functional_point_id, constrain:'align'} — IK-verified shared-table upright staging pose + next_arm regrasp/place check); "
                "'propose_pull_closer' ({object_id, arm:'auto'|'left'|'right', pull_distance_m:0.10} — IK-verified pull waypoints for far-border objects); "
                "'euler_to_quat' ({rpy_deg:[r,p,y]}); "
                "'quat_to_euler' ({quat_wxyz:[w,x,y,z]})."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": [
                            "vector_and_distance",
                            "offset_pose",
                            "rotate_pose",
                            "midpoint_pose",
                            "align_ee_for_object_target",
                            "preview_grasp_candidates",
                            "propose_obb_grasps",
                            "propose_reorient_handover",
                            "propose_pull_closer",
                            "euler_to_quat",
                            "quat_to_euler",
                        ],
                        "description": "Exact geometry/kinematics operation name.",
                    },
                    "params": {"type": "object", "description": "Operation-specific parameter dictionary matching the op signature above."},
                },
                "required": ["op", "params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp_object",
            "description": (
                "Open closed gripper first, approach, and close on object_id using native contact points, or pass both verbatim 7-D world EE poses "
                "(NOT TCP) from one `propose_obb_grasps` candidate. With verify_contact=true (default), verifies bilateral/non-empty pinch "
                "(not open touch or empty-closed graze) and auto-rolls back if missed. Pass lift_dz (e.g. 0.06-0.10) to also verify pickup atomically. "
                "Returns grasp_contact, bilateral_grasp, grasped, actual_opening_m, and lift_delta_z_m when supported."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "pre_grasp_dis": {"type": "number", "default": 0.06, "description": "Approach standoff distance in meters (default 0.06)."},
                    "grasp_dis": {"type": "number", "default": 0.0, "description": "Final grasp offset in meters (default 0.0)."},
                    "gripper_pos": {"type": "number", "default": 0.0, "description": "Closed gripper target in [0, 1] (default 0.0)."},
                    "lift_dz": {
                        "type": "number",
                        "default": 0.0,
                        "description": "Optional post-grasp lift verification distance in meters (e.g. 0.06-0.10; default 0.0). Auto-rolls back on contact loss or insufficient lift.",
                    },
                    "verify_contact": {
                        "type": "boolean",
                        "default": True,
                        "description": "Verify bilateral/non-empty gripper pinch and auto-rollback if missed (default true).",
                    },
                    "pre_grasp_pose_xyz_wxyz": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 7,
                        "maxItems": 7,
                        "description": "7-D world EE (NOT TCP) pre-grasp pose copied verbatim from one propose_obb_grasps candidate. Supply both poses.",
                    },
                    "grasp_pose_xyz_wxyz": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 7,
                        "maxItems": 7,
                        "description": "7-D world EE (NOT TCP) grasp pose copied verbatim from the same propose_obb_grasps candidate.",
                    },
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
                "to align the object's origin (or `functional_point_id`) with an explicit `target_pose` or a live destination functional point "
                "(`target_object_id` + `target_functional_point_id`; supply one or the other — `target_pose` takes precedence if both are passed), "
                "moves via `pre_dis` to `dis` along `pre_dis_axis`, optionally opens gripper, and optionally retreats by `retreat_dis`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_pose": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 3,
                        "maxItems": 7,
                        "description": "Target 7-D pose [x,y,z,qw,qx,qy,qz] (or 3-D [x,y,z] with identity orientation). Takes precedence over target_object_id if both are supplied.",
                    },
                    "target_object_id": {"type": "string", "description": "Destination object ID. Use with target_functional_point_id in place of target_pose."},
                    "target_functional_point_id": {"type": "integer", "description": "Functional point index on the destination object."},
                    "functional_point_id": {
                        "type": ["integer", "null"],
                        "description": "Optional functional point index on the held object to align with target_pose.",
                    },
                    "constrain": {
                        "type": "string",
                        "enum": ["align", "free", "auto"],
                        "default": "auto",
                        "description": "'align' aligns the target axes; 'free' aligns the support normal while allowing yaw; 'auto' chooses alignment from the grasp (default 'auto').",
                    },
                    "pre_dis": {"type": "number", "default": 0.06, "description": "Pre-placement standoff distance along pre_dis_axis (m, default 0.06)."},
                    "dis": {"type": "number", "default": 0.0, "description": "Final insertion/placement offset along pre_dis_axis (m, default 0.0; negative inserts past target point)."},
                    "pre_dis_axis": {
                        "type": "string",
                        "enum": ["fp", "grasp"],
                        "description": "Approach axis ('fp' uses target_pose local z-axis; 'grasp' uses gripper axis). Defaults to 'fp' when functional_point_id is set, else 'grasp'.",
                    },
                    "is_open": {"type": "boolean", "default": True, "description": "Whether to open the gripper after reaching placement pose (default true)."},
                    "retreat_dis": {
                        "type": "number",
                        "default": 0.0,
                        "description": "Optional retreat distance in meters after is_open=true (e.g. 0.06-0.10; default 0.0) so the gripper clears the released object.",
                    },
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
            "description": "Terminate exploration honestly only after testing both arms and relevant recovery paths (propose_obb_grasps, propose_reorient_handover, propose_pull_closer, rollback) and confirming rescue is physically/kinematically impossible.",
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
