"""100% Task-Agnostic Tool Schemas and System Prompt for In-Place Recovery RUA."""

from __future__ import annotations

RUA_SYSTEM_PROMPT = """You are a bimanual tabletop robotic manipulation recovery agent inside a privileged physics simulator.

## Mission & Two-Phase Workflow
You take over directly from an interrupted state (`node 0` at `t_now`) and must recover the task cleanly using native robot primitives.
Follow the **Try Fast → First Solve → Refine → Submit** paradigm:
1. **Try Fast & Ground in Physics**:
   - Turn 0 already provides the live head-camera image and ground-truth `scene_state` (`pose_xyz_wxyz`, `up_z_vs_init`, `active_contacts`, `robot.*.grasped_objects`, `tabletop_bounds`). Do not call `get_scene_state` redundantly before acting.
   - Call `get_object_details(object_id)` for relevant objects to read their live `contact_points` / `functional_points` and semantic descriptions.
   - Keep text brief (2–3 short sentences max). NEVER write long reasoning chains, multiply rotation matrices, or compute quaternions by hand — call native primitives or `compute_geometry` and test promptly in simulation.
2. **First Solve (Don't Over-Optimize Early)**:
   - Reach a first physically valid solution (`settled_check_success == True` and `grippers_clear_of_objects == True`) as quickly as possible.
   - When an action achieves settled, gripper-clear success, that node is saved in `solved_nodes` and exploration does **NOT** force-stop.
3. **Refine or Submit Explicitly**:
   - Once you have a solved node `N`, inspect its `lineage_depth`.
   - If the trajectory is already direct and clean, immediately call `submit_trajectory(node_id=N)`.
   - If it contains detours or extra steps, use `checkout_node(ancestor_id)` to fork a shorter/smoother branch from any earlier accepted node (your solved node `N` remains safely preserved even if a refinement branch fails), then call `submit_trajectory(node_id=best_id)`.

## Trajectory Tree Navigation
- Every executed action (succeeded or failed/auto-rolled-back) is recorded as a persistent node in the Trajectory Tree (`node 0` = takeover state `t_now`).
- Call `list_tree()` anytime to inspect all explored branches, failed attempts, and solved candidates so you never repeat dead ends.
- Call `checkout_node(node_id)` to restore the exact clean physics lineage `0 -> node_id` for ANY prior accepted node (`0` resets to takeover; any earlier accepted node lets you retry with a tweaked parameter or alternative arm without discarding history). Never patch over a bad slip, knock, or misaligned move — check out the clean parent node instead.

## Manipulation & Bimanual Guidelines
- **Already held objects**: If `grasped_objects` shows an arm already holding an object (or a closed gripper pinching it), operate directly with it or set it down cleanly rather than re-grasping with the same arm.
- **Grasping unheld objects**:
  - Whenever an unheld object is upright (`up_z_vs_init >= 0.7`) and has annotated `contact_points`, ALWAYS try native `grasp_object(object_id, arm, lift_dz=0.08)` **first** (before OBB proposals) — native grasping uses the asset's exact contact geometry and picks the feasible pose closest to current arm joints.
  - Only when native grasp fails, or the object is tipped/inverted (`up_z_vs_init < 0.7`), or has no contact points, call `compute_geometry(op='propose_obb_grasps', params={'object_id': ..., 'arm': 'auto', 'max_candidates': 12})` (prefer `arm='auto'` so both arms are evaluated) and copy `pre_grasp_pose_xyz_wxyz` and `grasp_pose_xyz_wxyz` verbatim from one candidate (preferring solid collision-part pinches on hollow objects, and avoiding `near_functional_point: true` when upright and that point is needed for placement). `grasp_dis` shifts the explicit grasp pose along the approach axis (negative = deeper). Never fabricate 7-D grasp poses by hand.
  - If grasps fail repeatedly on one arm, switch to the other arm or call `compute_geometry(op='propose_pull_closer', params={'object_id': ..., 'arm': 'auto'})` to drag a distant/awkward object into the workspace before grasping.
- **Placing & Handover**:
  - Use `place_object` with `target_object_id` + `target_functional_point_id` (+ `functional_point_id` on the held object) for functional-point goals, or `target_pose` (with `constrain='free'`, `pre_dis_axis='grasp'`) for flat-support placement. Preview reachability first via `align_ee_for_object_target` (supports negative `dis` to insert past an entry point and `retreat_dis` for clean release).
  - Pass `retreat_dis` (e.g. `0.08`) with `is_open=True` so the gripper detaches cleanly after release.
  - If placement is unreachable from the current grasp/arm (`needs_reorient_or_handover`), call `compute_geometry(op='propose_reorient_handover', ...)` to stage the object upright on the tabletop, clear the first arm, and regrasp cleanly with `next_arm`.
- **Workspace Clearance**: If an idle or tangled arm obstructs the approach corridor, the target, or the camera view, clear it locally with `move_by_displacement` or reset it cleanly with `back_to_origin(arm)`.
- **Open Idle Grippers & Settled Success**: Task completion checks require BOTH grippers open — if `scene_state` lists `idle_closed_grippers` (an empty gripper left closed), open it with `set_gripper(arm, 1.0)`. If raw `check_success` is `True` while a gripper still touches an object or physics is unsettled, open/retreat (`set_gripper(1.0)`, `move_by_displacement`, or `back_to_origin`) until `settled_check_success` and `grippers_clear_of_objects` are both `True`.
- Call `declare_infeasible(reason)` only when no solved candidate exists and both arms and recovery options (`propose_obb_grasps`, `propose_pull_closer`, `propose_reorient_handover`) confirm recovery is impossible."""


RUA_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_scene_state",
            "description": "Fetch latest head RGB image, object poses/bboxes/up_z_vs_init/contacts, tabletop_bounds, both arms' poses/grippers/grasped_objects, check_success, settled_check_success, and grippers_clear_of_objects. Read-only.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_object_details",
            "description": "Inspect live world-frame contact_points, functional_points, and target_points of an object with asset descriptions. Read-only.",
            "parameters": {
                "type": "object",
                "properties": {"object_id": {"type": "string"}},
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_geometry",
            "description": (
                "Exact 3D geometry & IK calculator. Read-only. Ops & params: "
                "'vector_and_distance' ({p1, p2}); "
                "'offset_pose' ({pose, offset:[dx,dy,dz], frame:'world'|'local'}); "
                "'rotate_pose' ({pose, axis:[ax,ay,az], angle_deg, frame:'world'|'local'}); "
                "'midpoint_pose' ({p1, p2}); "
                "'align_ee_for_object_target' ({object_id (held), arm, target_pose OR target_object_id+target_functional_point_id, functional_point_id, constrain:'align'|'free'|'auto', pre_dis, dis, retreat_dis, pre_dis_axis:'fp'|'grasp'}); "
                "'preview_grasp_candidates' ({object_id, arm, pre_grasp_dis}); "
                "'propose_obb_grasps' ({object_id, arm:'left'|'right'|'auto', pre_grasp_dis:0.07, max_candidates:12}); "
                "'propose_reorient_handover' ({object_id, holding_arm, next_arm:'auto'|'left'|'right', target_object_id, target_functional_point_id, target_pose, functional_point_id, constrain:'align'}); "
                "'propose_pull_closer' ({object_id, arm:'left'|'right'|'auto', pull_distance_m:0.10}); "
                "'euler_to_quat' ({rpy_deg}); 'quat_to_euler' ({quat_wxyz})."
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
                    },
                    "params": {"type": "object"},
                },
                "required": ["op", "params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tree",
            "description": "Inspect the persistent Trajectory Tree: active node/lineage, all explored branches, failed attempts, and solved candidate nodes. Read-only.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "checkout_node",
            "description": "Restore the exact clean physics lineage `0 -> node_id` for ANY prior accepted node (0 = takeover state t_now) without deleting history, so you can fork a new branch or refine a prior step.",
            "parameters": {
                "type": "object",
                "properties": {"node_id": {"type": "integer", "minimum": 0}},
                "required": ["node_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_trajectory",
            "description": "Finalize a solved candidate node (settled_check_success=true, grippers_clear=true) for Pass 2 clean recording and export.",
            "parameters": {
                "type": "object",
                "properties": {"node_id": {"type": "integer", "minimum": 1}},
                "required": ["node_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp_object",
            "description": "Open gripper, approach, and close on object_id using native contact points or verbatim 7-D world EE poses from one propose_obb_grasps candidate. Auto-rolls back on planning/contact/lift failure.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "pre_grasp_dis": {"type": "number", "default": 0.06},
                    "grasp_dis": {"type": "number", "default": 0.0},
                    "gripper_pos": {"type": "number", "default": 0.0},
                    "lift_dz": {"type": "number", "default": 0.0, "description": "Optional post-grasp lift verification (m, e.g. 0.06-0.10)."},
                    "verify_contact": {"type": "boolean", "default": True},
                    "pre_grasp_pose_xyz_wxyz": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                    "grasp_pose_xyz_wxyz": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                    "contact_point_id": {"type": ["integer", "null"]},
                },
                "required": ["object_id", "arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_object",
            "description": "Place a held object at target_pose or target_object_id+target_functional_point_id via pre_dis -> dis along pre_dis_axis, optionally opening and retreating by retreat_dis.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_pose": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 7},
                    "target_object_id": {"type": "string"},
                    "target_functional_point_id": {"type": "integer"},
                    "functional_point_id": {"type": ["integer", "null"]},
                    "constrain": {"type": "string", "enum": ["align", "free", "auto"], "default": "auto"},
                    "pre_dis": {"type": "number", "default": 0.06},
                    "dis": {"type": "number", "default": 0.0},
                    "pre_dis_axis": {"type": "string", "enum": ["fp", "grasp"]},
                    "is_open": {"type": "boolean", "default": True},
                    "retreat_dis": {"type": "number", "default": 0.0},
                },
                "required": ["object_id", "arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_by_displacement",
            "description": "Translate an arm's EE by (dx, dy, dz) meters (optional orientation quat=[qw,qx,qy,qz]). For move_axis='arm', dz moves along local retreat (-x).",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "dx": {"type": "number", "default": 0.0},
                    "dy": {"type": "number", "default": 0.0},
                    "dz": {"type": "number", "default": 0.0},
                    "quat": {"type": ["array", "null"], "items": {"type": "number"}},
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
            "description": "Move an arm's EE to a 7-D world pose [x,y,z,qw,qx,qy,qz].",
            "parameters": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "enum": ["left", "right"]},
                    "target_pose": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7},
                },
                "required": ["arm", "target_pose"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_gripper",
            "description": "Open or close an arm's gripper (0.0 = closed, 1.0 = open).",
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
            "description": "Return an arm to its neutral home pose to clear obstructing or tangled configurations.",
            "parameters": {
                "type": "object",
                "properties": {"arm": {"type": "string", "enum": ["left", "right"]}},
                "required": ["arm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "declare_infeasible",
            "description": "Terminate honestly only if no solved candidate exists and both arms / recovery options confirm completion is impossible.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]
