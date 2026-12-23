"""CPU-side VLM recovery agent for the resident simulator workers.

Call simulator tools over HTTP, stop exploration on task success, and request
the independent Pass 2 recording. Archive model exchanges and simulator observations.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import queue
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
import yaml

from etude.serving.rua_api import RUAApiDiagnostics, RUAApiKey, RUAJobQueue, load_rua_api_keys
from etude.serving.vlm_http import (
    ModelGatewayThrottled,
    check_model_response,
    check_model_stream_error,
    limit_deepseek_flash_images,
)
from .agent_tools import RUA_SYSTEM_PROMPT, RUA_TOOL_SCHEMAS

ETUDE_ROOT = Path(__file__).resolve().parents[4]
_CAUSAL_INITIAL_LEAD = 6
_CAUSAL_RETRY_LEAD = 16

_ACTION_TOOLS = frozenset(
    {
        "grasp_object",
        "place_object",
        "move_by_displacement",
        "move_to_pose",
        "set_gripper",
        "rollback",
    }
)
_READ_TOOLS = frozenset({"get_scene_state", "get_object_details", "compute_geometry"})
_MAX_FREE_INVALID_ARG_ERRORS = 5
_MAX_RETRY_WAIT_S = 300.0
_MAX_INFEASIBLE_REJECTIONS = 2
_GRASP_PROPOSAL_OPS = frozenset({"propose_obb_grasps", "preview_grasp_candidates"})


def _normalize_for_key(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if value != value:  # NaN
            return "NaN"
        rounded = round(value, 5)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(value, dict):
        return {str(k): _normalize_for_key(v) for k, v in sorted(value.items()) if v is not None}
    if isinstance(value, (list, tuple)):
        return [_normalize_for_key(v) for v in value]
    return str(value)


def _canonical_key(name: str, args: Dict[str, Any]) -> str:
    return json.dumps([name, _normalize_for_key(args)], sort_keys=True, separators=(",", ":"))


def _poses_close(p1: Any, p2: Any, tol: float = 1e-3) -> bool:
    if not isinstance(p1, (list, tuple)) or not isinstance(p2, (list, tuple)):
        return False
    if len(p1) < 3 or len(p2) < 3:
        return False
    try:
        a = [float(v) for v in p1[: min(len(p1), 7)]]
        b = [float(v) for v in p2[: min(len(p2), 7)]]
    except (TypeError, ValueError):
        return False
    if any(abs(a[i] - b[i]) > tol for i in range(3)):
        return False
    if len(a) >= 7 and len(b) >= 7:
        dot = abs(sum(a[i] * b[i] for i in range(3, 7)))
        if dot < 1.0 - tol * 2.0:
            return False
    return True


def _arm_held_objects(state: Optional[Dict[str, Any]], arm: str) -> set[str]:
    if not isinstance(state, dict) or arm not in ("left", "right"):
        return set()
    robot = (state.get("robot") or {}).get(arm) or {}
    if isinstance(robot.get("grasped_objects"), list):
        return {str(x) for x in robot["grasped_objects"]}
    is_open = bool(robot.get("is_open", False))
    if is_open:
        return set()
    held: set[str] = set()
    for oid, obj in (state.get("objects") or {}).items():
        if (obj.get("contacts") or {}).get(f"{arm}_gripper"):
            held.add(str(oid))
    return held


def _all_held_objects(state: Optional[Dict[str, Any]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for arm in ("left", "right"):
        objs = sorted(_arm_held_objects(state, arm))
        if objs:
            out[arm] = objs
    return out


def _evaluate_completion(
    state: Optional[Dict[str, Any]],
) -> Tuple[bool, bool, Optional[bool], Optional[bool]]:
    """Return (raw_ok, accepted, settled, grippers_clear), staying backward-compatible when fields are absent."""
    if not isinstance(state, dict):
        return False, False, None, None
    raw_ok = bool(state.get("check_success", False))
    settled_raw = state.get("settled_check_success", None)
    clear_raw = state.get("grippers_clear_of_objects", None)
    settled = None if settled_raw is None else bool(settled_raw)
    clear = None if clear_raw is None else bool(clear_raw)
    accepted = raw_ok and (True if settled is None else settled) and (True if clear is None else clear)
    return raw_ok, accepted, settled, clear


def _check_confirmed_unrecoverable(state: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    """Check privileged scene state to confirm whether any object is genuinely off-table / irretrievable."""
    if not isinstance(state, dict):
        return False, "No privileged scene state available to confirm unrecoverable."
    table_z = float(state.get("table_surface_z", 0.74) or 0.74)
    bounds = state.get("tabletop_bounds") or {}
    min_xy = bounds.get("min_xy")
    max_xy = bounds.get("max_xy")
    reasons: List[str] = []
    for oid, obj in (state.get("objects") or {}).items():
        pose = obj.get("pose_xyz_wxyz") or []
        if len(pose) < 3:
            continue
        x, y, z = float(pose[0]), float(pose[1]), float(pose[2])
        bbox = obj.get("bbox_world") or {}
        bmax = bbox.get("max")
        contacts = obj.get("contacts") or {}
        supported = bool(
            contacts.get("table") or contacts.get("left_gripper") or contacts.get("right_gripper")
        )
        dxyz = float(obj.get("delta_xyz_from_init") or 0.0)
        if (isinstance(bmax, list) and len(bmax) >= 3 and float(bmax[2]) < table_z - 0.02) or z < table_z - 0.08:
            reasons.append(f"{oid} fell below tabletop (z={z:.3f} < {table_z:.3f})")
        elif (
            isinstance(min_xy, list)
            and isinstance(max_xy, list)
            and len(min_xy) >= 2
            and len(max_xy) >= 2
            and (not supported)
            and dxyz > 0.02
            and (
                x < float(min_xy[0]) - 0.10
                or x > float(max_xy[0]) + 0.10
                or y < float(min_xy[1]) - 0.10
                or y > float(max_xy[1]) + 0.10
            )
        ):
            reasons.append(f"{oid} is unsupported far outside tabletop bounds (xy=[{x:.3f},{y:.3f}])")
    if reasons:
        return True, "; ".join(reasons)
    return False, "All objects remain on or near the tabletop within recovery bounds."


def _compact_scene_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"check_success": state.get("check_success")}
    if "settled_check_success" in state:
        out["settled_check_success"] = state["settled_check_success"]
    if "grippers_clear_of_objects" in state:
        out["grippers_clear_of_objects"] = state["grippers_clear_of_objects"]
    objs = state.get("objects") or {}
    out["object_positions"] = {
        oid: [round(float(v), 4) for v in obj["pose_xyz_wxyz"][:3]]
        for oid, obj in objs.items()
        if isinstance(obj.get("pose_xyz_wxyz"), list) and len(obj["pose_xyz_wxyz"]) >= 3
    }
    up_zs = {
        oid: obj["up_z_vs_init"]
        for oid, obj in objs.items()
        if obj.get("up_z_vs_init") is not None
    }
    if up_zs:
        out["up_z_vs_init"] = up_zs
    out["active_contacts"] = state.get("active_contacts", [])
    robot = state.get("robot") or {}
    robot_compact: Dict[str, Any] = {}
    for arm in ("left", "right"):
        rinfo = robot.get(arm)
        if not isinstance(rinfo, dict):
            continue
        rc: Dict[str, Any] = {}
        if "gripper_val" in rinfo:
            rc["gripper_val"] = rinfo["gripper_val"]
        if "actual_opening_m" in rinfo:
            rc["actual_opening_m"] = rinfo["actual_opening_m"]
        if "grasped_objects" in rinfo:
            rc["grasped_objects"] = rinfo["grasped_objects"]
        if rc:
            robot_compact[arm] = rc
    if robot_compact:
        out["robot"] = robot_compact
    return out


def _compact_object_details_schema(result: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("object_id", "model_name", "actor_type"):
        if key in result:
            out[key] = result[key]
    fps = result.get("functional_points")
    if isinstance(fps, list):
        out["functional_points"] = [
            {"id": p.get("id"), "description": p.get("description", "")} for p in fps
        ]
    cps = result.get("contact_points")
    if isinstance(cps, list):
        out["contact_points_count"] = len(cps)
        descs = sorted({str(p.get("description", "")).strip() for p in cps if str(p.get("description", "")).strip()})
        if descs:
            out["contact_point_descriptions"] = descs[:4]
    tps = result.get("target_points")
    if isinstance(tps, list) and tps:
        out["target_points"] = [
            {"id": p.get("id"), "description": p.get("description", "")} for p in tps
        ]
    return out


def _compact_tool_result(result: Dict[str, Any], discarded: bool, tool_name: str = "") -> Dict[str, Any]:
    keys = (
        "ok", "error", "rolled_back", "rolled_back_to", "dropped_steps", "step_idx",
        "stack_depth", "check_success", "settled_check_success", "grippers_clear_of_objects",
        "planning_failure", "object_id", "model_name", "arm", "reachable", "solver_status",
        "base_horizontal_distance_m", "needs_reorient_or_handover", "recommended_arm",
        "num_feasible", "pre_grasp_feasible", "requires_held_object", "grasp_contact",
        "bilateral_grasp", "grasped", "actual_opening_m", "lift_delta_z_m",
        "unchanged_since_turn", "observation_status", "outcome_feedback", "completion_status",
        "loop_warning", "repeated_action_warning", "budget_note",
        "action_budget_remaining", "turns_remaining",
    )
    compact: Dict[str, Any] = {key: result[key] for key in keys if key in result}
    state = result.get("scene_state")
    if discarded:
        compact["discarded_by_rollback"] = True
        compact["compacted"] = True
        compact["observation"] = (
            "Discarded by rollback. Compact outcome preserved so you know why this branch was reverted."
        )
        if isinstance(state, dict):
            compact["scene_state"] = _compact_scene_summary(state)
        return compact

    if tool_name == "get_object_details" or ("functional_points" in result and "contact_points" in result):
        compact.update(_compact_object_details_schema(result))
    if isinstance(state, dict):
        compact["scene_state"] = _compact_scene_summary(state)
    cands = result.get("candidates")
    if isinstance(cands, list):
        compact["candidate_summary"] = [
            {k: c[k] for k in ("candidate_id", "arm", "grasp_type", "contact_point_id", "reachable") if k in c}
            for c in cands[:12]
        ]
    compact["compacted"] = True
    if "observation" not in compact:
        compact["note"] = (
            "Older tool output compacted to save context (fields were hidden, not empty). "
            "Query again only if you need the full omitted coordinates/candidates."
        )
    return compact


def _request_messages(
    messages: List[Dict[str, Any]],
    observations: Dict[int, Dict[str, Any]],
    current_epoch: Optional[int] = None,
    current_object_poses: Optional[Dict[str, List[float]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Keep protocol pairing, active reference details, and recent observations while compacting old results."""
    live_items = sorted(
        ((idx, entry) for idx, entry in observations.items() if not entry.get("discarded")),
        key=lambda item: (item[1].get("turn", 0), item[0]),
    )
    img_live = [(idx, e) for idx, e in live_items if e.get("image")]
    scene_keep_turns: set[int] = set()
    if img_live:
        scene_keep_turns.add(img_live[-1][1]["turn"])
        for _, e in reversed(img_live):
            if e.get("ok") is True or e.get("tool_name") == "get_scene_state":
                scene_keep_turns.add(e["turn"])
                break
        for _, e in reversed(img_live):
            if len(scene_keep_turns) >= 2:
                break
            scene_keep_turns.add(e["turn"])
    else:
        scene_turns_all = sorted({e["turn"] for _, e in live_items if "scene_state" in e["result"]})
        scene_keep_turns.update(scene_turns_all[-2:])

    # Always keep the single latest live scene_state turn even if it was headless/cached without image.
    latest_scene_items = [e for _, e in live_items if "scene_state" in e["result"]]
    if latest_scene_items:
        scene_keep_turns.add(latest_scene_items[-1]["turn"])

    non_scene_turns = sorted({e["turn"] for _, e in live_items if "scene_state" not in e["result"]})
    recent_read_turns = set(non_scene_turns[-2:])

    latest_details: Dict[str, int] = {}
    latest_grasp_props: Dict[Tuple[Any, Any, Any], int] = {}
    for idx, e in live_items:
        res = e["result"]
        if "error" in res:
            continue
        tname = e.get("tool_name") or ""
        is_details = tname == "get_object_details" or ("contact_points" in res and "functional_points" in res)
        if is_details:
            oid = e.get("object_id") or res.get("object_id")
            if oid:
                same_epoch = current_epoch is not None and e.get("epoch") == current_epoch
                same_pose = bool(
                    current_object_poses
                    and oid in current_object_poses
                    and _poses_close(res.get("pose_xyz_wxyz"), current_object_poses[oid], tol=1e-3)
                )
                if same_epoch or same_pose:
                    latest_details[str(oid)] = idx
        geom_op = e.get("geom_op")
        if (
            geom_op in _GRASP_PROPOSAL_OPS
            and current_epoch is not None
            and e.get("epoch") == current_epoch
        ):
            oid = e.get("object_id") or res.get("object_id")
            arm = e.get("arm") or res.get("arm")
            latest_grasp_props[(geom_op, oid, arm)] = idx

    pinned_indices = set(latest_details.values()) | set(latest_grasp_props.values())
    request = list(messages)
    compacted = 0
    for index, entry in observations.items():
        discarded = bool(entry.get("discarded"))
        has_scene = "scene_state" in entry["result"]
        keep = (not discarded) and (
            index in pinned_indices
            or entry["turn"] in (scene_keep_turns if has_scene else recent_read_turns)
        )
        entry["last_kept"] = keep
        if not keep:
            content = json.dumps(
                _compact_tool_result(entry["result"], discarded, tool_name=str(entry.get("tool_name") or "")),
                ensure_ascii=False,
            )
            request[index] = {**request[index], "content": content}
            compacted += 1
    image_count = sum(
        item.get("type") == "image_url"
        for msg in request if isinstance(msg.get("content"), list)
        for item in msg["content"]
    )
    return request, {"images": image_count, "compacted_tool_results": compacted}


def _summarize_action_args(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    keep = (
        "object_id", "arm", "contact_point_id", "pre_grasp_dis", "grasp_dis", "lift_dz",
        "verify_contact", "functional_point_id", "target_object_id", "target_functional_point_id",
        "constrain", "pre_dis", "dis", "pre_dis_axis", "is_open", "retreat_dis",
        "dx", "dy", "dz", "move_axis", "target_pos", "to_step",
    )
    summary: Dict[str, Any] = {k: args[k] for k in keep if k in args and args[k] is not None}
    if tool_name == "grasp_object" and args.get("grasp_pose_xyz_wxyz") is not None:
        gp = args["grasp_pose_xyz_wxyz"]
        summary["explicit_grasp_xyz"] = [round(float(v), 3) for v in gp[:3]] if isinstance(gp, list) and len(gp) >= 3 else True
    if "target_pose" in args and isinstance(args["target_pose"], list) and len(args["target_pose"]) >= 3:
        summary["target_xyz"] = [round(float(v), 3) for v in args["target_pose"][:3]]
    return summary


def _compute_outcome_feedback(
    tool_name: str,
    args: Dict[str, Any],
    prev_state: Optional[Dict[str, Any]],
    new_state: Optional[Dict[str, Any]],
    sim_res: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not isinstance(new_state, dict) or not sim_res.get("ok"):
        return None
    fb: Dict[str, Any] = {}
    prev_objs = (prev_state or {}).get("objects") or {}
    new_objs = new_state.get("objects") or {}
    moved: Dict[str, Any] = {}
    for oid, nobj in new_objs.items():
        pobj = prev_objs.get(oid)
        if not isinstance(pobj, dict):
            continue
        pp = pobj.get("pose_xyz_wxyz") or []
        np_ = nobj.get("pose_xyz_wxyz") or []
        if len(pp) < 3 or len(np_) < 3:
            continue
        dx, dy, dz = float(np_[0]) - float(pp[0]), float(np_[1]) - float(pp[1]), float(np_[2]) - float(pp[2])
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        pup, nup = pobj.get("up_z_vs_init"), nobj.get("up_z_vs_init")
        up_chg = (pup is not None and nup is not None and abs(float(nup) - float(pup)) >= 0.05)
        if dist >= 0.005 or up_chg:
            entry: Dict[str, Any] = {"delta_xyz": [round(dx, 4), round(dy, 4), round(dz, 4)], "dist_m": round(dist, 4)}
            if pup is not None and nup is not None:
                entry["up_z"] = [round(float(pup), 3), round(float(nup), 3)]
            moved[oid] = entry
    if moved:
        fb["moved_objects"] = moved

    arm = str(args.get("arm", "")).lower()
    if arm in ("left", "right"):
        new_robot_arm = (new_state.get("robot") or {}).get(arm) or {}
        is_release = (
            (tool_name == "set_gripper" and float(args.get("target_pos", 1.0) or 1.0) >= 0.5)
            or (tool_name == "place_object" and bool(args.get("is_open", True)))
        )
        if not is_release and prev_state is not None:
            prev_held = _arm_held_objects(prev_state, arm)
            dropped = sorted(
                oid for oid in prev_held
                if not ((new_objs.get(oid) or {}).get("contacts") or {}).get(f"{arm}_gripper")
            )
            if dropped:
                fb["dropped_objects"] = dropped
                fb["hint"] = (
                    f"{dropped} lost {arm}_gripper contact during {tool_name} (slip/drop). "
                    "Rollback to BEFORE the grasp step (not to the grasp step) and try a different grasp_type or arm."
                )

        if tool_name == "grasp_object":
            oid = str(args.get("object_id", ""))
            gc = sim_res.get("grasp_contact")
            grasped = sim_res.get("grasped")
            if gc is False or grasped is False:
                fb["grasp_failed_to_secure"] = True
                if gc is True and new_robot_arm.get("is_open") is True:
                    fb["hint"] = "Fake open-gripper touch (not a grasp). Rollback and retry with propose_obb_grasps or the other arm."
                else:
                    fb["hint"] = "Gripper closed without securing the object. Rollback and try propose_obb_grasps (max_candidates=12) or the other arm."
            elif gc is True and sim_res.get("bilateral_grasp") is not True:
                opening = sim_res.get("actual_opening_m", new_robot_arm.get("actual_opening_m"))
                on_table = bool(((new_objs.get(oid) or {}).get("contacts") or {}).get("table"))
                if opening is not None and float(opening) <= 0.004 and on_table:
                    fb["shallow_grasp_warning"] = (
                        "Gripper closed very narrow while object still touches table (possible hollow/rim graze). "
                        "Verify lift; if it slips, rollback to before the grasp."
                    )
                elif float(args.get("lift_dz", 0.0) or 0.0) <= 0.0 and sim_res.get("lift_delta_z_m") is None:
                    fb["verify_lift_hint"] = "Grasp contacted object without lift_dz verification; lift slightly to confirm pickup before placing."

        if is_release:
            retained = sorted(
                oid for oid, nobj in new_objs.items()
                if (nobj.get("contacts") or {}).get(f"{arm}_gripper")
            )
            if retained:
                fb["contact_retained_after_release"] = retained
                fb["hint"] = (
                    f"{arm}_gripper still touches {retained} after release. "
                    "Retreat locally with move_by_displacement so the gripper detaches cleanly."
                )

        if tool_name == "place_object":
            oid = str(args.get("object_id", ""))
            if oid and oid not in moved and oid not in _arm_held_objects(new_state, arm):
                fb["place_no_motion"] = f"{oid} barely moved (<5mm) during place_object; it may have slipped before reaching the target."

    return fb or None


def _is_invalid_arg_action_error(tool_name: str, sim_res: Dict[str, Any]) -> bool:
    if sim_res.get("ok"):
        return False
    if tool_name == "rollback" and "Invalid to_step" in str(sim_res.get("error", "")):
        return True
    if not sim_res.get("rolled_back") and sim_res.get("planning_failure") is None:
        return True
    pf = sim_res.get("planning_failure")
    if isinstance(pf, list) and pf and all(isinstance(d, dict) and d.get("stage") == "tool_parameters" for d in pf):
        return True
    return False


def _is_non_retryable_http_error(exc: Exception) -> bool:
    return (
        isinstance(exc, requests.HTTPError)
        and exc.response is not None
        and 400 <= exc.response.status_code < 500
        and exc.response.status_code != 429
    )


class SimServerClient:
    """Thin HTTP client for `src/etude/serving/sim_server.py`."""

    def __init__(self, base_url: str = "http://127.0.0.1:18102", timeout: float = 360.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        resp = requests.post(self.base_url + path, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def health(self) -> Dict[str, Any]:
        resp = requests.get(self.base_url + "/health", timeout=15.0)
        resp.raise_for_status()
        return resp.json()

    def reset_episode(
        self,
        task_name: str,
        seed: int,
        executed_actions: List[List[float]],
        t_start: int,
    ) -> Dict[str, Any]:
        return self._post(
            "/reset_episode",
            {
                "task_name": task_name,
                "seed": int(seed),
                "executed_actions": executed_actions,
                "t_start": int(t_start),
            },
        )

    def smoke_snapshot(self) -> Dict[str, Any]:
        return self._post("/smoke_snapshot", {})

    def scene_state(self, include_image: bool = True) -> Dict[str, Any]:
        return self._post("/scene_state", {"include_image": bool(include_image)})

    def object_details(self, object_id: str) -> Dict[str, Any]:
        return self._post("/object_details", {"object_id": str(object_id)})

    def compute_geometry(self, op: str, params: Dict[str, Any]) -> Dict[str, Any]:
        return self._post("/compute_geometry", {"op": str(op), "params": params})

    def exec_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        return self._post("/exec_tool", {"tool_name": str(tool_name), "args": args})

    def rollback(self, to_step: int) -> Dict[str, Any]:
        return self._post("/rollback", {"to_step": int(to_step)})

    def record_clean(
        self,
        save_freq: int,
        save_traj_path: str,
        preview_video_path: str,
        base_video_path: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._post(
            "/record_clean",
            {
                "save_freq": int(save_freq),
                "save_traj_path": str(save_traj_path),
                "preview_video_path": str(preview_video_path),
                "base_video_path": str(base_video_path),
                "metadata": metadata,
            },
        )


class PrivilegedRUAAgent:
    """Multi-turn native tool-calling VLM rescue agent backed by SimServerClient."""

    def __init__(
        self,
        api_config_path: Path,
        sim_url: str = "http://127.0.0.1:18102",
        model_override: str = "deepseek-flash",
        max_tokens: int = 16384,
        max_action_ops: int = 30,
        max_total_turns: int = 60,
        temperature: float = 0.0,
        max_retries: int = 5,
        log_prefix: str = "",
        api_diagnostics: Optional[RUAApiDiagnostics] = None,
    ) -> None:
        if int(max_tokens) < 8192:
            raise ValueError(f"max_tokens must be >= 8192, got {max_tokens}")
        with open(api_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        prov_name = cfg.get("default_provider") or next(iter(cfg["providers"].keys()))
        prov = cfg["providers"][prov_name]
        self.base_url = str(prov["base_url"]).rstrip("/")
        self.api_diagnostics = api_diagnostics
        self.api_key = api_diagnostics.key.secret if api_diagnostics else str(prov["api_key"])
        self.model = str(model_override or prov["model"])
        self.max_tokens = int(max_tokens)
        self.max_action_ops = int(max_action_ops)
        self.max_total_turns = int(max_total_turns)
        self.temperature = float(temperature)
        self.max_retries = int(max_retries)
        self.log_prefix = str(log_prefix)
        self.sim = SimServerClient(base_url=sim_url)

    def _call_chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tool_choice: str = "auto",
        *,
        turn: Optional[int] = None,
        t_start: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], float]:
        payload = {
            "model": self.model,
            "messages": limit_deepseek_flash_images(messages, self.model),
            "tools": RUA_TOOL_SCHEMAS,
            "tool_choice": tool_choice,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        endpoint = self.base_url + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err: Optional[Exception] = None
        diagnostics = self.api_diagnostics
        for attempt in range(1, self.max_retries + 1):
            if diagnostics:
                diagnostics.key.wait()
            t0 = time.perf_counter()
            response = None
            try:
                with requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=(20, 240),
                    stream=True,
                ) as resp:
                    response = resp
                    if diagnostics and not resp.ok:
                        diagnostics.path.parent.mkdir(parents=True, exist_ok=True)
                        diagnostics.record(
                            endpoint, payload, turn=turn, t_start=t_start, attempt=attempt,
                            kind="http_error", detail=resp.text, response=resp,
                        )
                    check_model_response(resp)

                    reasoning_parts: List[str] = []
                    content_parts: List[str] = []
                    tc_by_idx: Dict[int, Dict[str, Any]] = {}
                    finish_reason: Optional[str] = None
                    usage: Dict[str, Any] = {}
                    saw_sse_data = False

                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        saw_sse_data = True
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if chunk.get("error"):
                            if diagnostics:
                                diagnostics.path.parent.mkdir(parents=True, exist_ok=True)
                                diagnostics.record(
                                    endpoint, payload, turn=turn, t_start=t_start, attempt=attempt,
                                    kind="stream_error", detail=json.dumps(chunk["error"]), response=resp,
                                )
                            check_model_stream_error(chunk["error"], resp.headers.get("Retry-After", ""))
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
                        delta = c0.get("delta") or {}
                        if delta.get("reasoning_content"):
                            reasoning_parts.append(str(delta["reasoning_content"]))
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
                        for tc_delta in delta.get("tool_calls") or []:
                            idx = int(tc_delta.get("index", 0))
                            entry = tc_by_idx.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc_delta.get("id"):
                                entry["id"] = str(tc_delta["id"])
                            fn = tc_delta.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += str(fn["arguments"])

                latency = time.perf_counter() - t0
                tool_calls = [tc_by_idx[i] for i in sorted(tc_by_idx.keys())]
                if not saw_sse_data or (not content_parts and not reasoning_parts and not tool_calls and finish_reason is None):
                    raise RuntimeError("Empty or non-SSE 200 response from model gateway")
                return (
                    {
                        "content": "".join(content_parts) or None,
                        "reasoning_content": "".join(reasoning_parts) or None,
                        "tool_calls": tool_calls or None,
                        "finish_reason": finish_reason,
                        "usage": usage,
                    },
                    latency,
                )
            except Exception as exc:
                if _is_non_retryable_http_error(exc):
                    raise
                last_err = exc
                retry_after = float(getattr(exc, "retry_after_s", 0.0) or 0.0)
                if retry_after > _MAX_RETRY_WAIT_S:
                    raise RuntimeError(
                        f"RUA VLM gateway retry_after_s={retry_after:.0f}s exceeds {_MAX_RETRY_WAIT_S:.0f}s cap"
                    ) from exc
                wait = min(_MAX_RETRY_WAIT_S, max(retry_after, min(30.0, 2.0 * (2 ** (attempt - 1))))) + random.uniform(0.2, 1.5)
                if diagnostics and (response is None or response.ok):
                    diagnostics.path.parent.mkdir(parents=True, exist_ok=True)
                    diagnostics.record(
                        endpoint, payload, turn=turn, t_start=t_start, attempt=attempt,
                        kind=type(exc).__name__, detail=str(exc), response=response,
                    )
                if diagnostics and isinstance(exc, ModelGatewayThrottled):
                    diagnostics.key.defer(wait)
                print(
                    f"  {self.log_prefix}[RUA API retry {attempt}/{self.max_retries}] model={self.model} err={exc} (sleep {wait:.1f}s)",
                    flush=True,
                )
                if attempt < self.max_retries:
                    time.sleep(wait)
        raise RuntimeError(f"RUA VLM API failed after {self.max_retries} attempts: {last_err}")

    def rescue_single_attempt(
        self,
        episode_dir: Path,
        out_dir: Path,
        track: str,
        t_start: int,
        inspector_diagnosis: Dict[str, Any],
        save_freq: int = 15,
        verify_unrecoverable_gate: bool = False,
    ) -> Dict[str, Any]:
        """Execute one full Pass 1 (exploration) + Pass 2 (clean recording) rescue attempt."""
        episode_dir = Path(episode_dir).resolve()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        # Clean stale outputs from any prior attempt or rerun in the same directory
        stale_obs = out_dir / "observations"
        if stale_obs.is_dir():
            shutil.rmtree(stale_obs)
        for stale_file in (out_dir / "rescue_traj.pt", out_dir / "rescue_preview.mp4"):
            if stale_file.is_file():
                stale_file.unlink()

        trace = torch.load(episode_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
        task_name = str(trace["task_name"])
        seed = int(trace["seed"])
        instruction = str(trace["instruction"])
        executed_actions = [list(map(float, row)) for row in trace["executed_actions"]]

        t_wall0 = time.perf_counter()
        requested_t_start = int(t_start)
        trace_box: Dict[str, Any] = {
            "episode_name": episode_dir.name,
            "task_name": task_name,
            "seed": seed,
            "track": track,
            "requested_t_start": requested_t_start,
            "t_start": requested_t_start,
            "model": self.model,
            "termination_reason": "init",
            "total_tokens": {"prompt": 0, "completion": 0, "total": 0},
            "total_api_sec": 0.0,
            "turns": [],
            "active_turn_rec": None,
            "active_tc_log": None,
            "skipped": False,
            "error": None,
        }
        try:
            return self._rescue_single_attempt_impl(
                episode_dir=episode_dir,
                out_dir=out_dir,
                task_name=task_name,
                seed=seed,
                instruction=instruction,
                executed_actions=executed_actions,
                track=track,
                requested_t_start=requested_t_start,
                inspector_diagnosis=inspector_diagnosis,
                save_freq=save_freq,
                verify_unrecoverable_gate=verify_unrecoverable_gate,
                t_wall0=t_wall0,
                trace_box=trace_box,
            )
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            trace_box["termination_reason"] = "execution_error"
            trace_box["error"] = err_str
            active_turn = trace_box.get("active_turn_rec")
            active_tc = trace_box.get("active_tc_log")
            if active_tc is not None and (active_turn is None or active_tc not in active_turn["tool_calls"]):
                active_tc["status"] = "exception"
                active_tc["error"] = err_str
                if active_turn is not None:
                    active_turn["tool_calls"].append(active_tc)
            if active_turn is not None and active_turn not in trace_box["turns"]:
                active_turn["exception"] = err_str
                trace_box["turns"].append(active_turn)
            raise
        finally:
            if not trace_box.get("skipped", False):
                conv_archive: Dict[str, Any] = {
                    "episode_name": trace_box["episode_name"],
                    "task_name": trace_box["task_name"],
                    "seed": trace_box["seed"],
                    "track": trace_box["track"],
                    "t_start": trace_box["t_start"],
                    "model": trace_box["model"],
                    "termination_reason": trace_box["termination_reason"],
                    "total_tokens": trace_box["total_tokens"],
                    "total_api_sec": round(float(trace_box["total_api_sec"]), 3),
                    "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
                    "turns": trace_box["turns"],
                }
                if trace_box["t_start"] != trace_box["requested_t_start"]:
                    conv_archive["requested_t_start"] = trace_box["requested_t_start"]
                if trace_box.get("error") is not None:
                    conv_archive["error"] = trace_box["error"]
                (out_dir / "conversation_trace.json").write_text(
                    json.dumps(conv_archive, indent=2, ensure_ascii=False), encoding="utf-8"
                )

    def _rescue_single_attempt_impl(
        self,
        *,
        episode_dir: Path,
        out_dir: Path,
        task_name: str,
        seed: int,
        instruction: str,
        executed_actions: List[List[float]],
        track: str,
        requested_t_start: int,
        inspector_diagnosis: Dict[str, Any],
        save_freq: int,
        verify_unrecoverable_gate: bool,
        t_wall0: float,
        trace_box: Dict[str, Any],
    ) -> Dict[str, Any]:
        reset_res = self.sim.reset_episode(
            task_name=task_name,
            seed=seed,
            executed_actions=executed_actions,
            t_start=requested_t_start,
        )
        actual_t_start = int(reset_res.get("t_start", requested_t_start))
        trace_box["t_start"] = actual_t_start
        init_img_b64 = reset_res.pop("head_rgb_b64", None)
        ref_demo_b64 = reset_res.pop("reference_demo_9grid_b64", None)
        task_full_desc = str(reset_res.get("task_full_description") or "").strip()
        init_state = reset_res["scene_state"]

        # Context hints from Step 2A-v2 Inspector (purely advisory, task-agnostic)
        cp = inspector_diagnosis.get("causal_path") or {}
        rp = inspector_diagnosis.get("recovery_path") or {}
        feas = str(rp.get("recovery_feasibility", "uncertain"))
        inspector_unrecoverable_overridden = False
        unrecoverable_check_reason: Optional[str] = None
        if track == "inplace_recovery" and feas == "unrecoverable" and verify_unrecoverable_gate:
            confirmed, reason = _check_confirmed_unrecoverable(init_state)
            unrecoverable_check_reason = reason
            if confirmed:
                skip_res: Dict[str, Any] = {
                    "episode_name": episode_dir.name,
                    "task_name": task_name,
                    "seed": seed,
                    "instruction": instruction,
                    "track": track,
                    "t_start": actual_t_start,
                    "upstream_feasibility": feas,
                    "skipped": True,
                    "unrecoverable_verified_in_sim": True,
                    "unrecoverable_evidence": reason,
                    "termination_reason": "skipped_unrecoverable_by_inspector_gate",
                    "hard_gate_passed": False,
                    "pass1_check_success": False,
                    "pass2_check_success": False,
                    "exploration_action_ops": 0,
                    "clean_steps": 0,
                    "recorded_frames": 0,
                    "total_tokens": {"prompt": 0, "completion": 0, "total": 0},
                    "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
                }
                if actual_t_start != requested_t_start:
                    skip_res["requested_t_start"] = requested_t_start
                (out_dir / "result.json").write_text(
                    json.dumps(skip_res, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                trace_box["skipped"] = True
                return skip_res
            inspector_unrecoverable_overridden = True

        if track == "causal_prevention":
            # Keep causal_prevention completely free of upstream Inspector diagnostic prose/bias;
            # Inspector ONLY determines the takeover step `t_start`.
            advisory = (
                f"Taking over mid-episode at step={actual_t_start}. "
                f"Continue cleanly from the live state below to complete the goal."
            )
        else:
            override_warning = (
                "IMPORTANT: Privileged `scene_state` below (`up_z_vs_init`, `pose_xyz_wxyz`, `active_contacts`, "
                "`robot.*.actual_opening_m`, `grasped_objects`) is ground truth; if the visual-only Inspector "
                "rationale above contradicts it, ALWAYS trust `scene_state`."
            )
            rec_think = rp.get("recovery_think")
            if not rec_think:
                rec_think = (
                    "None (Inspector marked `unrecoverable`, overridden because privileged scene state shows "
                    f"objects remain recoverable: {unrecoverable_check_reason}; inspect live state directly)."
                    if inspector_unrecoverable_overridden
                    else "None provided; plan directly from the live privileged scene state."
                )
            advisory = (
                f"Track: `inplace_recovery` (taking over at alarm step t_now={actual_t_start}; feasibility={feas}"
                + (" [overridden: on-table]" if inspector_unrecoverable_overridden else "")
                + ").\n"
                f"Upstream failure mechanism: `{cp.get('failure_mechanism', 'unknown')}`.\n"
                f"Upstream rationale: {rp.get('recovery_rationale', '')}\n"
                f"Advisory direction: {rec_think}\n"
                f"{override_warning}"
            )

        raw_init_ok, init_accepted, init_settled, init_clear = _evaluate_completion(init_state)
        init_raw_note = ""
        if raw_init_ok and not init_accepted:
            init_raw_note = (
                f"\n- **Note**: raw `check_success` is `True` at takeover, but "
                f"`settled_check_success={init_settled}`, `grippers_clear_of_objects={init_clear}`. "
                f"Open/retreat any touching gripper or stabilize the object until accepted.\n"
            )

        full_desc_line = (
            f"- Canonical task workflow summary: \"{task_full_desc}\"\n" if task_full_desc else ""
        )
        image_guide_line = (
            "- Attached images:\n"
            "  - **Image 1**: 9-frame same-scene reference success demonstration (`1/9 START` → `9/9 GOAL`, left-to-right, top-to-bottom).\n"
            "  - **Image 2**: Live head-camera view at current takeover state `S_0`.\n"
            "  - First locate where **Image 2** and `scene_state` sit along **Image 1**, then execute only the remaining forward stages cleanly (do NOT repeat already-completed stages).\n"
            if ref_demo_b64
            else "- The live initial `scene_state` and head image are already attached — do NOT call `get_scene_state` again before acting.\n"
        )

        turn0_text = (
            f"## Rescue Task Setup\n"
            f"- Task: `{task_name}` (seed={seed})\n"
            f"- Instruction: \"{instruction}\"\n"
            f"{full_desc_line}"
            f"- {advisory}\n"
            f"- Action/Rollback budget: **{self.max_action_ops}** operations; "
            f"total turn limit: **{self.max_total_turns}** turns (including read-only queries `get_scene_state`, `get_object_details`, `compute_geometry`).\n"
            f"- Current checkpoint stack depth: `0` (checkpoint `0` = initial takeover state `S_0`).\n"
            f"{image_guide_line}"
            f"- Do NOT call `get_scene_state` again before acting.{init_raw_note}\n\n"
            f"## Initial Privileged Scene State\n"
            f"```json\n{json.dumps(init_state, indent=2)}\n```\n\n"
            f"Start by inspecting `get_object_details` for the relevant objects so you know their exact contact/functional points and descriptions, then execute clean actions to reach settled, gripper-clear `check_success == True`."
        )

        turn0_blocks: List[Dict[str, Any]] = []
        if ref_demo_b64:
            turn0_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ref_demo_b64}"}})
        if init_img_b64:
            turn0_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{init_img_b64}"}})
        turn0_blocks.append({"type": "text", "text": turn0_text})

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": RUA_SYSTEM_PROMPT},
            {"role": "user", "content": turn0_blocks},
        ]
        observations: Dict[int, Dict[str, Any]] = {}
        # Pre-seed get_scene_state cache with Turn 0 (message index 1, never compacted)
        read_results: Dict[str, Tuple[int, Optional[int], Dict[str, Any], Optional[str]]] = {
            _canonical_key("get_scene_state", {}): (
                0,
                1,
                {"stack_depth": 0, "scene_state": init_state},
                init_img_b64,
            )
        }
        current_depth = 0
        checkpoint_epoch = 0
        last_scene_state: Dict[str, Any] = init_state
        clean_sig: List[str] = []
        active_ledger_refs: List[Dict[str, Any]] = []
        tried_from_sig: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
        rollback_return_counts: Dict[Tuple[str, ...], int] = {}

        def _current_obj_poses() -> Dict[str, List[float]]:
            return {
                oid: obj["pose_xyz_wxyz"]
                for oid, obj in (last_scene_state.get("objects") or {}).items()
                if isinstance(obj.get("pose_xyz_wxyz"), list)
            }

        def archive_image(filename: str, encoded: Optional[str]) -> Optional[str]:
            if not encoded:
                return None
            image_dir = out_dir / "observations"
            image_dir.mkdir(exist_ok=True)
            path = image_dir / filename
            path.write_bytes(base64.b64decode(encoded))
            return str(path.relative_to(out_dir))

        def add_observation(
            turn: int,
            log: Dict[str, Any],
            result: Dict[str, Any],
            image: Optional[str],
            tool_name: str = "",
            args: Optional[Dict[str, Any]] = None,
        ) -> int:
            nonlocal current_depth
            new_depth = result.get("stack_depth", current_depth)
            if result.get("ok") and "rolled_back_to" in result:
                for entry in observations.values():
                    if entry["depth"] > new_depth and entry["discarded"] is False:
                        entry["discarded"] = True
                        entry["log"]["discarded_by_rollback_at_turn"] = turn
            current_depth = new_depth
            a = args or {}
            params = a.get("params") if isinstance(a.get("params"), dict) else {}
            msg_idx = len(messages)
            observations[msg_idx] = {
                "turn": turn,
                "depth": current_depth,
                "epoch": checkpoint_epoch,
                "tool_name": tool_name,
                "object_id": a.get("object_id") or params.get("object_id") or result.get("object_id"),
                "arm": a.get("arm") or params.get("arm") or result.get("arm"),
                "geom_op": a.get("op") if tool_name == "compute_geometry" else None,
                "ok": result.get("ok"),
                "discarded": False,
                "result": result,
                "image": bool(image),
                "last_kept": True,
                "log": log,
            }
            content: Any = json.dumps(result, ensure_ascii=False)
            if image:
                content = [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
                    {"type": "text", "text": content},
                ]
            messages.append({"role": "tool", "tool_call_id": log["id"], "content": content})
            log["result"] = result
            log["image"] = archive_image(f"turn{turn:02d}_tool{len(observations):03d}.jpg", image)
            return msg_idx

        trace_turns: List[Dict[str, Any]] = trace_box["turns"]
        trace_turns.append(
            {
                "turn": 0,
                "role": "user_takeover_init",
                "t_start": actual_t_start,
                "reset_timings": {
                    "setup_sec": reset_res.get("setup_sec"),
                    "replay_sec": reset_res.get("replay_sec"),
                    "reference_demo_sec": reset_res.get("reference_demo_sec"),
                    "s0_capture_ms": reset_res.get("s0_capture_ms"),
                },
                "text": turn0_text,
                "reference_demo_image": archive_image("turn00_reference_demo_9grid.jpg", ref_demo_b64),
                "image": archive_image("turn00_takeover.jpg", init_img_b64),
            }
        )

        action_ops_used = 0
        free_invalid_arg_errors = 0
        rollback_count = 0
        auto_rollback_count = 0
        read_queries_used = 0
        consecutive_read_turns = 0
        duplicate_reads_in_epoch = 0
        unreachable_align_in_epoch = 0
        consecutive_length_trunc = 0
        truncated_turns = 0
        infeasible_rejections = 0
        arms_attempted_grasp: set[str] = set()
        native_grasp_failed = False
        used_obb_propose = False
        used_reorient_or_pull = False
        place_failed_while_holding = False
        pass1_raw_check_success = raw_init_ok
        pass1_settled_check_success = init_settled
        pass1_grippers_clear = init_clear
        pass1_success = init_accepted
        declared_infeasible_reason: Optional[str] = None
        termination_reason = "budget_exhausted"
        total_tokens = trace_box["total_tokens"]
        total_api_sec = 0.0

        if pass1_success:
            termination_reason = "already_succeeded_at_t_start"

        for turn_idx in range(1, self.max_total_turns + 1):
            if pass1_success or declared_infeasible_reason is not None:
                break
            if action_ops_used >= self.max_action_ops:
                termination_reason = "action_budget_exhausted"
                break

            turns_rem_str = f"{self.max_total_turns - turn_idx}/{self.max_total_turns}"
            request, context_metrics = _request_messages(
                messages,
                observations,
                current_epoch=checkpoint_epoch,
                current_object_poses=_current_obj_poses(),
            )
            tool_choice = "required" if consecutive_length_trunc else "auto"
            resp, latency = self._call_chat_stream(
                request, tool_choice=tool_choice, turn=turn_idx, t_start=actual_t_start
            )
            total_api_sec += latency
            trace_box["total_api_sec"] = total_api_sec
            usage = resp.get("usage") or {}
            total_tokens["prompt"] += int(usage.get("prompt_tokens", 0) or 0)
            total_tokens["completion"] += int(usage.get("completion_tokens", 0) or 0)
            total_tokens["total"] += int(usage.get("total_tokens", 0) or 0)

            tool_calls = resp.get("tool_calls") or []
            fin_reason = resp.get("finish_reason")

            turn_rec: Dict[str, Any] = {
                "turn": turn_idx,
                "api_latency_sec": round(latency, 3),
                "finish_reason": fin_reason,
                "usage": usage,
                "request_context": context_metrics,
                "tool_choice": tool_choice,
                "reasoning_content": resp.get("reasoning_content"),
                "content": resp.get("content"),
                "tool_calls": [],
            }
            trace_box["active_turn_rec"] = turn_rec
            trace_box["active_tc_log"] = None

            if not tool_calls or fin_reason == "length":
                if fin_reason == "length":
                    truncated_turns += 1
                    consecutive_length_trunc += 1
                    print(
                        f"    {self.log_prefix}[Turn {turn_idx}] TRUNCATED (length, {latency:.1f}s, comp_tok={usage.get('completion_tokens')}) "
                        f"consec={consecutive_length_trunc}/3",
                        flush=True,
                    )
                    held_now = _all_held_objects(last_scene_state)
                    held_str = json.dumps(held_now) if held_now else "none"
                    nudge = (
                        f"Your previous response hit the token limit before emitting a tool call. "
                        f"Anchor: stack_depth={current_depth}, held={held_str}, "
                        f"action_budget={self.max_action_ops - action_ops_used}/{self.max_action_ops}, turns_remaining={turns_rem_str}. "
                        f"Stop all math/coordinate derivations. Write at most 2 short sentences and immediately invoke ONE tool "
                        f"(or `declare_infeasible` if confirmed impossible)."
                    )
                    assistant_placeholder = "[Previous response was cut off before a complete tool turn.]"
                    turn_rec["unexecuted_tool_calls"] = tool_calls
                    messages.append({"role": "assistant", "content": assistant_placeholder})
                    messages.append({"role": "user", "content": nudge})
                    turn_rec["nudge"] = nudge
                    trace_turns.append(turn_rec)
                    trace_box["active_turn_rec"] = None
                    if consecutive_length_trunc >= 3:
                        termination_reason = "repeated_reasoning_truncation"
                        break
                    continue

                consecutive_length_trunc = 0
                messages.append({"role": "assistant", "content": resp.get("content") or ""})
                nudge = (
                    f"Please call one of the available tools (action budget: "
                    f"{self.max_action_ops - action_ops_used}/{self.max_action_ops}, turns remaining: {turns_rem_str}), "
                    f"or call `declare_infeasible` if rescue is impossible."
                )
                print(f"    {self.log_prefix}[Turn {turn_idx}] NO_TOOL ({latency:.1f}s, fin={fin_reason}) -> nudging", flush=True)
                messages.append({"role": "user", "content": nudge})
                turn_rec["nudge"] = nudge
                trace_turns.append(turn_rec)
                trace_box["active_turn_rec"] = None
                continue

            consecutive_length_trunc = 0
            for index, tc in enumerate(tool_calls):
                if not tc.get("id"):
                    tc["id"] = f"call_{turn_idx}_{index}"
            assistant_msg: Dict[str, Any] = {"role": "assistant", "content": resp.get("content"), "tool_calls": tool_calls}
            messages.append(assistant_msg)

            turn_had_action = False
            turn_had_read = False
            prior_action_failed_in_turn = False
            turn_terminated = False
            for index, tc in enumerate(tool_calls):
                trace_box["active_tc_log"] = None
                tc_id = tc.get("id") or f"call_{turn_idx}_{index}"
                fn_name = (tc.get("function") or {}).get("name", "")
                raw_args = (tc.get("function") or {}).get("arguments", "{}")
                if turn_terminated:
                    msg = json.dumps({"skipped": True, "reason": "Turn already terminated by an earlier tool call."})
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                    turn_rec["tool_calls"].append({"id": tc_id, "name": fn_name, "args": {}, "status": "skipped_after_termination"})
                    continue
                try:
                    parsed_args = json.loads(raw_args) if raw_args else {}
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Expected a JSON object")
                except Exception as exc:
                    parsed_args = {"_parse_error": str(exc), "_raw": raw_args}

                tc_log: Dict[str, Any] = {"id": tc_id, "name": fn_name, "args": parsed_args}
                trace_box["active_tc_log"] = tc_log

                if "_parse_error" in parsed_args:
                    msg = f"Invalid JSON arguments for {fn_name}: {parsed_args['_parse_error']}"
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                    tc_log["status"] = "parse_error"
                    turn_rec["tool_calls"].append(tc_log)
                    continue

                if fn_name == "declare_infeasible":
                    can_reject = (
                        infeasible_rejections < _MAX_INFEASIBLE_REJECTIONS
                        and (action_ops_used + 2) <= self.max_action_ops
                        and (turn_idx + 2) <= self.max_total_turns
                    )
                    missing_avenue: Optional[str] = None
                    if can_reject:
                        held_now = _all_held_objects(last_scene_state)
                        if action_ops_used == 0 and not (used_obb_propose and len(arms_attempted_grasp) >= 2):
                            missing_avenue = "no physical actions have been attempted yet"
                        elif native_grasp_failed and not used_obb_propose and not held_now:
                            missing_avenue = "`propose_obb_grasps` (with `arm='auto'`, `max_candidates=12`) has not been tried after native grasp failure"
                        elif len(arms_attempted_grasp) == 1 and not held_now:
                            tried_arm = next(iter(arms_attempted_grasp))
                            other_arm = "right" if tried_arm == "left" else "left"
                            missing_avenue = f"only the `{tried_arm}` arm has been tested; try `{other_arm}` (or `arm='auto'`)"
                        elif place_failed_while_holding and held_now and not used_reorient_or_pull:
                            missing_avenue = "`propose_reorient_handover` has not been tried to stage/reorient or hand over the held object"
                    if missing_avenue is not None:
                        infeasible_rejections += 1
                        reject_msg = (
                            f"Premature `declare_infeasible` rejected ({infeasible_rejections}/{_MAX_INFEASIBLE_REJECTIONS}): "
                            f"{missing_avenue}. Verify this recovery avenue before declaring infeasible "
                            f"(action budget: {self.max_action_ops - action_ops_used}/{self.max_action_ops}, turns remaining: {turns_rem_str})."
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": reject_msg})
                        tc_log["status"] = "rejected_premature"
                        turn_rec["tool_calls"].append(tc_log)
                        continue
                    declared_infeasible_reason = str(parsed_args.get("reason", "Declared infeasible by agent."))
                    termination_reason = "declared_infeasible"
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": "Recorded infeasible declaration."})
                    tc_log["status"] = "declared_infeasible"
                    turn_rec["tool_calls"].append(tc_log)
                    turn_terminated = True
                    continue

                if fn_name in _READ_TOOLS:
                    turn_had_read = True
                    read_queries_used += 1
                    read_key = _canonical_key(fn_name, parsed_args)
                    cached = read_results.get(read_key)
                    if cached is not None:
                        cached_turn, cached_msg_idx, cached_result, cached_img = cached
                        still_visible = (
                            cached_msg_idx == 1
                            or (cached_msg_idx in observations and bool(observations[cached_msg_idx].get("last_kept", False)))
                        )
                        sim_res = dict(cached_result)
                        sim_res["unchanged_since_turn"] = cached_turn
                        if still_visible:
                            duplicate_reads_in_epoch += 1
                            sim_res["observation_status"] = (
                                f"This exact query is already visible from turn {cached_turn} at the current checkpoint. "
                                "Use that result, change parameters, or take an action."
                            )
                        else:
                            sim_res["observation_status"] = (
                                f"Re-supplied cached result (unchanged since turn {cached_turn}; earlier copy was compacted)."
                            )
                        img_b64 = cached_img
                    elif fn_name == "get_scene_state":
                        sim_res = self.sim.scene_state(include_image=True)
                        img_b64 = sim_res.pop("head_rgb_b64", None)
                    elif fn_name == "get_object_details":
                        sim_res = self.sim.object_details(str(parsed_args.get("object_id", "")))
                        img_b64 = sim_res.pop("head_rgb_b64", None)
                    else:
                        sim_res = self.sim.compute_geometry(
                            op=str(parsed_args.get("op", "")),
                            params=parsed_args.get("params") or {},
                        )
                        img_b64 = sim_res.pop("head_rgb_b64", None)

                    raw_cache_copy = dict(sim_res) if cached is None else None
                    has_err = isinstance(sim_res, dict) and ("error" in sim_res)
                    if fn_name == "compute_geometry":
                        geom_op = str(parsed_args.get("op", ""))
                        gparams = parsed_args.get("params") or {}
                        garm = str(gparams.get("arm", "")).lower()
                        if geom_op == "propose_obb_grasps" and not has_err:
                            used_obb_propose = True
                            if garm == "auto":
                                arms_attempted_grasp.update({"left", "right"})
                            elif garm in ("left", "right"):
                                arms_attempted_grasp.add(garm)
                        elif geom_op == "preview_grasp_candidates" and not has_err and garm in ("left", "right"):
                            cands = sim_res.get("candidates") or []
                            if cands and not any(c.get("reachable") for c in cands):
                                arms_attempted_grasp.add(garm)
                        elif geom_op in ("propose_reorient_handover", "propose_pull_closer") and not has_err:
                            used_reorient_or_pull = True
                        elif geom_op == "align_ee_for_object_target":
                            if sim_res.get("reachable") is False or sim_res.get("requires_held_object"):
                                unreachable_align_in_epoch += 1

                    if consecutive_read_turns >= 4 or unreachable_align_in_epoch >= 4 or duplicate_reads_in_epoch >= 3:
                        urgency = "URGENT: " if consecutive_read_turns >= 8 else ""
                        sim_res["loop_warning"] = (
                            f"{urgency}Many consecutive read-only queries without acting "
                            f"(read_turns={consecutive_read_turns + 1}, unreachable_align={unreachable_align_in_epoch}, "
                            f"duplicate_reads={duplicate_reads_in_epoch}, turns_remaining={turns_rem_str}). "
                            "Execute an action, switch arm/strategy, try `propose_reorient_handover`, "
                            "rollback, or call `declare_infeasible`."
                        )
                    sim_res["turns_remaining"] = turns_rem_str
                    msg_idx = add_observation(turn_idx, tc_log, sim_res, img_b64, tool_name=fn_name, args=parsed_args)
                    if cached is None and raw_cache_copy is not None and not has_err:
                        read_results[read_key] = (turn_idx, msg_idx, raw_cache_copy, img_b64)
                    elif cached is not None:
                        read_results[read_key] = (cached[0], msg_idx, cached[2], cached[3])
                    if fn_name == "get_scene_state" and isinstance(sim_res.get("scene_state"), dict):
                        last_scene_state = sim_res["scene_state"]
                    tc_log["status"] = "error" if has_err else ("cached" if cached is not None else "ok")
                    if has_err:
                        tc_log["error"] = sim_res.get("error")
                    tc_log["result_summary"] = sim_res if fn_name != "get_scene_state" else {
                        "stack_depth": sim_res.get("stack_depth"),
                        "check_success": (sim_res.get("scene_state") or {}).get("check_success"),
                    }
                    turn_rec["tool_calls"].append(tc_log)
                    continue

                if fn_name in _ACTION_TOOLS:
                    if prior_action_failed_in_turn:
                        skip_payload = {
                            "ok": False,
                            "skipped": True,
                            "error": "Skipped because an earlier action in this same turn failed.",
                        }
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(skip_payload)})
                        tc_log["status"] = "skipped_after_failure"
                        turn_rec["tool_calls"].append(tc_log)
                        continue
                    if action_ops_used >= self.max_action_ops:
                        msg = (
                            f"Action/rollback budget exhausted (0/{self.max_action_ops} remaining, turns remaining: {turns_rem_str}). "
                            "Call `declare_infeasible` with an objective summary."
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                        tc_log["status"] = "budget_exhausted"
                        turn_rec["tool_calls"].append(tc_log)
                        continue

                    turn_had_action = True
                    prev_state = last_scene_state
                    sig_before = tuple(clean_sig)
                    act_key = _canonical_key(fn_name, parsed_args) if fn_name != "rollback" else None
                    prior_repeat = None
                    if act_key is not None:
                        for prev_rec in tried_from_sig.get(sig_before, []):
                            if prev_rec["_key"] == act_key:
                                prior_repeat = prev_rec
                                break

                    if fn_name == "rollback":
                        raw_to = parsed_args.get("to_step", 0)
                        if raw_to is None or isinstance(raw_to, bool):
                            sim_res = {"ok": False, "error": f"Invalid to_step={raw_to!r}. Must be an integer."}
                        else:
                            try:
                                to_step_int = int(raw_to)
                            except (TypeError, ValueError):
                                sim_res = {"ok": False, "error": f"Invalid to_step={raw_to!r}. Must be an integer."}
                            else:
                                sim_res = self.sim.rollback(to_step_int)
                                if sim_res.get("ok"):
                                    rollback_count += 1
                    else:
                        sim_res = self.sim.exec_tool(fn_name, parsed_args)
                        if sim_res.get("rolled_back"):
                            auto_rollback_count += 1

                    invalid_arg = _is_invalid_arg_action_error(fn_name, sim_res)
                    if invalid_arg and free_invalid_arg_errors < _MAX_FREE_INVALID_ARG_ERRORS:
                        free_invalid_arg_errors += 1
                        sim_res["budget_note"] = (
                            f"Invalid-argument error (free {free_invalid_arg_errors}/{_MAX_FREE_INVALID_ARG_ERRORS}; "
                            f"still counts toward turns_remaining={turns_rem_str})."
                        )
                    else:
                        action_ops_used += 1

                    new_state = sim_res.get("scene_state") if isinstance(sim_res.get("scene_state"), dict) else None
                    if sim_res.get("ok"):
                        checkpoint_epoch += 1
                        read_results.clear()
                        duplicate_reads_in_epoch = 0
                        unreachable_align_in_epoch = 0
                    else:
                        prior_action_failed_in_turn = True

                    # Track recovery-avenue exploration for soft declare_infeasible guard
                    if fn_name == "grasp_object":
                        garm = str(parsed_args.get("arm", "")).lower()
                        if garm in ("left", "right"):
                            arms_attempted_grasp.add(garm)
                        if (
                            parsed_args.get("grasp_pose_xyz_wxyz") is None
                            and (not sim_res.get("ok") or sim_res.get("grasp_contact") is False or sim_res.get("grasped") is False)
                        ):
                            native_grasp_failed = True
                    elif fn_name == "place_object" and not sim_res.get("ok") and _all_held_objects(prev_state):
                        place_failed_while_holding = True

                    if prior_repeat is not None and fn_name != "rollback":
                        sim_res["repeated_action_warning"] = (
                            f"You already tried this exact `{fn_name}` from checkpoint {len(sig_before)} "
                            f"(prior outcome: {prior_repeat['outcome']}). "
                            "Change parameters, try a different candidate/arm, or rollback earlier."
                        )

                    outcome_fb: Optional[Dict[str, Any]] = None
                    if fn_name == "rollback" and sim_res.get("ok"):
                        target_depth = int(sim_res.get("rolled_back_to", sim_res.get("stack_depth", 0)))
                        for ref in active_ledger_refs[target_depth:]:
                            ref["rolled_back_at_turn"] = turn_idx
                        clean_sig = clean_sig[:target_depth]
                        active_ledger_refs = active_ledger_refs[:target_depth]
                        sig_after = tuple(clean_sig)
                        rollback_return_counts[sig_after] = rollback_return_counts.get(sig_after, 0) + 1
                        prev_tried = [
                            {k: v for k, v in rec.items() if k != "_key"}
                            for rec in tried_from_sig.get(sig_after, [])[-10:]
                        ]
                        if prev_tried:
                            sim_res["previously_tried_from_this_checkpoint"] = prev_tried
                        if target_depth > 0 and rollback_return_counts[sig_after] >= 2:
                            had_drops = any(rec.get("had_drop") for rec in tried_from_sig.get(sig_after, []))
                            reason_txt = "after slips/drops" if had_drops else "without completing the task from this state"
                            sim_res["rollback_hint"] = (
                                f"You have rolled back to checkpoint {target_depth} {rollback_return_counts[sig_after]} times "
                                f"{reason_txt}. The action(s) leading into checkpoint {target_depth} (e.g. grasp pose, arm choice, "
                                f"or earlier placement) may be unsuitable; consider rolling back earlier (e.g. to checkpoint {target_depth - 1} or 0) "
                                "to try a different grasp or arm."
                            )
                    elif fn_name != "rollback":
                        outcome_fb = _compute_outcome_feedback(fn_name, parsed_args, prev_state, new_state, sim_res)
                        if outcome_fb:
                            sim_res["outcome_feedback"] = outcome_fb
                        if sim_res.get("ok"):
                            if outcome_fb and outcome_fb.get("dropped_objects"):
                                out_tag = f"slipped/dropped {outcome_fb['dropped_objects']}"
                            elif outcome_fb and outcome_fb.get("grasp_failed_to_secure"):
                                out_tag = "ok_no_grasp"
                            elif outcome_fb and outcome_fb.get("place_no_motion"):
                                out_tag = "ok_no_motion"
                            else:
                                out_tag = f"ok (step {sim_res.get('step_idx')})"
                        else:
                            out_tag = f"failed: {str(sim_res.get('error', 'unknown'))[:120]}"
                        ledger_rec: Dict[str, Any] = {
                            "_key": act_key,
                            "turn": turn_idx,
                            "tool": fn_name,
                            "args": _summarize_action_args(fn_name, parsed_args),
                            "ok": bool(sim_res.get("ok")),
                            "outcome": out_tag,
                            "had_drop": bool(outcome_fb and outcome_fb.get("dropped_objects")),
                        }
                        tried_from_sig.setdefault(sig_before, []).append(ledger_rec)
                        if len(tried_from_sig[sig_before]) > 20:
                            tried_from_sig[sig_before] = tried_from_sig[sig_before][-20:]
                        if sim_res.get("ok") and act_key is not None:
                            clean_sig.append(act_key)
                            active_ledger_refs.append(ledger_rec)

                    img_b64 = sim_res.pop("head_rgb_b64", None)
                    raw_chk, accepted_chk, settled_chk, clear_chk = _evaluate_completion(new_state)
                    if new_state is not None and (sim_res.get("ok") or sim_res.get("rolled_back")):
                        last_scene_state = new_state
                        if sim_res.get("ok"):
                            pass1_raw_check_success = pass1_raw_check_success or raw_chk
                            pass1_settled_check_success = settled_chk
                            pass1_grippers_clear = clear_chk

                    if sim_res.get("ok") and raw_chk and not accepted_chk:
                        block_reasons: List[str] = []
                        if clear_chk is False:
                            block_reasons.append("grippers_clear_of_objects is False (gripper still touches an object)")
                        if settled_chk is False:
                            block_reasons.append("settled_check_success is False (object did not remain in success after settling)")
                        sim_res["completion_status"] = {
                            "raw_check_success": True,
                            "settled_check_success": settled_chk,
                            "grippers_clear_of_objects": clear_chk,
                            "accepted": False,
                            "reason": "; ".join(block_reasons),
                            "next_step": "Do NOT stop yet. Open/retreat the touching gripper locally (`set_gripper(1.0)` and/or `move_by_displacement`) or re-seat the object cleanly until accepted.",
                        }

                    sim_res["action_budget_remaining"] = f"{self.max_action_ops - action_ops_used}/{self.max_action_ops}"
                    sim_res["turns_remaining"] = turns_rem_str
                    add_observation(turn_idx, tc_log, sim_res, img_b64, tool_name=fn_name, args=parsed_args)
                    status_str = (
                        "ok"
                        if sim_res.get("ok")
                        else ("failed_rolled_back" if sim_res.get("rolled_back") else "failed")
                    )
                    tc_log.update(
                        {
                            "status": status_str,
                            "stack_depth": sim_res.get("stack_depth"),
                            "check_success": raw_chk,
                            "accepted_success": bool(sim_res.get("ok") and accepted_chk),
                            "error": sim_res.get("error"),
                            "elapsed_sec": sim_res.get("elapsed_sec"),
                        }
                    )
                    turn_rec["tool_calls"].append(tc_log)

                    if sim_res.get("ok") and accepted_chk:
                        pass1_success = True
                        termination_reason = "pass1_check_success"
                        turn_terminated = True
                    continue

                err_msg = f"Unknown tool '{fn_name}'."
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                tc_log["status"] = "unknown_tool"
                turn_rec["tool_calls"].append(tc_log)

            if turn_had_action:
                consecutive_read_turns = 0
            elif turn_had_read:
                consecutive_read_turns += 1

            trace_turns.append(turn_rec)
            trace_box["active_turn_rec"] = None
            trace_box["active_tc_log"] = None
            tc_brief = ", ".join(
                f"{c['name']}:{c.get('status')}(st={c.get('stack_depth')},ok={c.get('check_success')})"
                for c in turn_rec["tool_calls"]
            )
            print(
                f"    {self.log_prefix}[Turn {turn_idx}] {latency:.1f}s | tok={usage.get('prompt_tokens',0)}+{usage.get('completion_tokens',0)} | "
                f"ops={action_ops_used}/{self.max_action_ops} | {tc_brief}",
                flush=True,
            )

        # Pass 2: Clean Contiguous Recording ONLY if Pass 1 succeeded with at least one clean action!
        pass2_res: Optional[Dict[str, Any]] = None
        traj_path = out_dir / "rescue_traj.pt"
        preview_path = out_dir / "rescue_preview.mp4"
        if pass1_success and termination_reason != "already_succeeded_at_t_start" and current_depth > 0:
            pass2_res = self.sim.record_clean(
                save_freq=save_freq,
                save_traj_path=str(traj_path),
                preview_video_path=str(preview_path),
                base_video_path=str(episode_dir / "full_video.mp4"),
                metadata={
                    "episode_name": episode_dir.name,
                    "track": track,
                    "instruction": instruction,
                    "inspector_diagnosis": inspector_diagnosis,
                },
            )
            if not pass2_res.get("hard_gate_passed"):
                termination_reason = "pass2_hard_gate_failed"

        trace_box["termination_reason"] = termination_reason
        trace_box["total_api_sec"] = total_api_sec

        # Save result.json
        result: Dict[str, Any] = {
            "episode_name": episode_dir.name,
            "task_name": task_name,
            "seed": seed,
            "instruction": instruction,
            "track": track,
            "t_start": actual_t_start,
            "model": self.model,
            "termination_reason": termination_reason,
            "declared_infeasible_reason": declared_infeasible_reason,
            "exploration_action_ops": action_ops_used,
            "free_invalid_arg_errors": free_invalid_arg_errors,
            "infeasible_rejections": infeasible_rejections,
            "truncated_turns": truncated_turns,
            "read_queries_used": read_queries_used,
            "explicit_rollbacks": rollback_count,
            "auto_plan_rollbacks": auto_rollback_count,
            "raw_check_success": pass1_raw_check_success,
            "pass1_raw_check_success": pass1_raw_check_success,
            "pass1_settled_check_success": pass1_settled_check_success,
            "pass1_grippers_clear": pass1_grippers_clear,
            "pass1_check_success": pass1_success,
            "pass2_plan_success": bool(pass2_res.get("pass2_plan_success")) if pass2_res else False,
            "pass2_check_success": bool(pass2_res.get("pass2_check_success")) if pass2_res else False,
            "pass2_settled_success": pass2_res.get("pass2_settled_success") if pass2_res else None,
            "pass2_grippers_clear": pass2_res.get("pass2_grippers_clear") if pass2_res else None,
            "pass2_final_state": pass2_res.get("pass2_final_state") if pass2_res else None,
            "pass2_integrity_passed": bool(pass2_res.get("integrity_passed")) if pass2_res else False,
            "pass2_integrity_errors": pass2_res.get("integrity_errors", []) if pass2_res else [],
            "pass2_replay_error": pass2_res.get("replay_error") if pass2_res else None,
            "pass2_replay_mode": pass2_res.get("replay_mode") if pass2_res else None,
            "pass2_used_fresh_reset_fallback": bool(pass2_res.get("used_fresh_reset_fallback", False)) if pass2_res else False,
            "hard_gate_passed": bool(pass2_res.get("hard_gate_passed")) if pass2_res else False,
            "clean_steps": int(pass2_res.get("clean_steps", 0)) if pass2_res else 0,
            "recorded_frames": int(pass2_res.get("num_frames", 0)) if pass2_res else 0,
            "clean_tool_trace": pass2_res.get("clean_tool_trace", []) if pass2_res else [],
            "saved_traj_path": pass2_res.get("saved_traj_path") if pass2_res else None,
            "preview_video_path": pass2_res.get("preview_video_path") if pass2_res else None,
            "inspector_unrecoverable_overridden": inspector_unrecoverable_overridden,
            "total_tokens": total_tokens,
            "total_api_sec": round(total_api_sec, 3),
            "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
        }
        if actual_t_start != requested_t_start:
            result["requested_t_start"] = requested_t_start
        if unrecoverable_check_reason is not None:
            result["unrecoverable_check_reason"] = unrecoverable_check_reason
        (out_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return result


def _resolve_episode_dir(rollout_dirs: List[Path], ep_name: str, task_name: str = "") -> Path:
    """Locate an episode rollout directory across flat or multi-task directory layouts."""
    for base in rollout_dirs:
        direct = base / ep_name
        if (direct / "replay_trace.pt").is_file():
            return direct
        if task_name:
            nested = base / task_name / ep_name
            if (nested / "replay_trace.pt").is_file():
                return nested
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir():
                    cand = child / ep_name
                    if (cand / "replay_trace.pt").is_file():
                        return cand
    raise FileNotFoundError(f"Episode '{ep_name}' not found under {[str(p) for p in rollout_dirs]}")


def _resolve_worker_urls(
    sim_url: str,
    sim_urls: Optional[List[str]] = None,
    workers_json_path: Optional[Path] = None,
    expected_rua_pkg: Optional[str] = None,
) -> List[str]:
    """Load active SimServer worker pool URLs from `outputs/sim_workers.json` (or explicit URL list)."""
    urls: List[str] = []
    if sim_urls:
        urls = [u.rstrip("/") for u in sim_urls if u.strip()]
    elif workers_json_path is not None and Path(workers_json_path).exists():
        manifest = json.loads(Path(workers_json_path).read_text(encoding="utf-8"))
        for w in manifest.get("workers") or []:
            u = w.get("url") or f"http://{manifest.get('host', '127.0.0.1')}:{w['port']}"
            urls.append(str(u).rstrip("/"))
    if not urls:
        urls = [sim_url.rstrip("/")]

    # Verify /health on every discovered worker URL
    healthy: List[str] = []
    for u in urls:
        try:
            h = SimServerClient(base_url=u).health()
            if h.get("status") == "ok":
                healthy.append(u)
                rua_pkg = h.get("rua_pkg")
                if expected_rua_pkg and rua_pkg and rua_pkg != expected_rua_pkg:
                    print(
                        f"[RUABatch] WARNING: Worker {u} loaded rua_pkg={rua_pkg}, expected {expected_rua_pkg}",
                        flush=True,
                    )
                print(
                    f"[RUABatch] Worker READY: {u} | gpu={h.get('gpu_name')} | "
                    f"vram_alloc={h.get('vram_alloc_gb')}GB | rua_pkg={rua_pkg}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[RUABatch] WARNING: Worker {u} failed /health: {exc}", flush=True)
    if not healthy:
        raise RuntimeError(f"No healthy SimServer workers available from {urls}")
    return healthy


def run_batch(
    rollout_dir: Path | List[Path],
    inspector_summary_path: Path,
    output_dir: Path,
    sim_url: str = "http://127.0.0.1:18102",
    sim_urls: Optional[List[str]] = None,
    workers_json_path: Optional[Path] = None,
    api_config_path: Path = ETUDE_ROOT / "configs/api.yaml",
    api_keys_path: Optional[Path] = None,
    model: str = "deepseek-flash",
    max_tokens: int = 16384,
    max_action_ops: int = 30,
    max_total_turns: int = 60,
    save_freq: int = 15,
    episodes: Optional[List[str]] = None,
    tracks: Optional[List[str]] = None,
    verify_unrecoverable: bool = True,
    max_inplace_retries: int = 1,
    resume: bool = False,
) -> Dict[str, Any]:
    """Run Track 1 causal prevention with -6/-16 fallback (supports multi-key rotation, resume & incremental summary)."""
    t_batch0 = time.perf_counter()
    rollout_dirs = [Path(p).resolve() for p in (rollout_dir if isinstance(rollout_dir, (list, tuple)) else [rollout_dir])]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tracks_set = set(tracks or ["causal_prevention"])

    insp = json.loads(Path(inspector_summary_path).read_text(encoding="utf-8"))
    ep_records = insp["episodes"]
    if episodes is not None:
        ep_records = [e for e in ep_records if e["episode_name"] in episodes]

    def _load_resumable(ep_name: str, track: str) -> Optional[Dict[str, Any]]:
        if not resume:
            return None
        rpath = output_dir / ep_name / track / "result.json"
        if not rpath.is_file():
            return None
        try:
            data = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict) or data.get("termination_reason") == "execution_error":
            return None
        if data.get("hard_gate_passed") and not (output_dir / ep_name / track / "rescue_traj.pt").is_file():
            return None
        return data

    summary_entries: List[Dict[str, Any]] = []
    runnable_jobs: List[Tuple[int, str, Dict[str, Any]]] = []  # (priority, track, ep_rec)
    resumed_count = 0

    for ep_rec in ep_records:
        ep_name = ep_rec["episode_name"]
        rp = ep_rec.get("recovery_path") or {}
        if ep_rec.get("_validation") is not None and not bool(ep_rec["_validation"].get("all_valid", True)):
            print(f"[RUABatch] WARNING: {ep_name} has inspector _validation.all_valid=False", flush=True)
        raw_t_now = ep_rec.get("t_now")
        t_now = int(raw_t_now) if raw_t_now is not None else 0
        feas = str(rp.get("recovery_feasibility", "uncertain"))

        if "inplace_recovery" in tracks_set:
            prev_t2 = _load_resumable(ep_name, "inplace_recovery")
            if prev_t2 is not None:
                resumed_count += 1
                summary_entries.append(prev_t2)
            elif feas == "unrecoverable" and not verify_unrecoverable:
                out_t2 = output_dir / ep_name / "inplace_recovery"
                out_t2.mkdir(parents=True, exist_ok=True)
                skip_res = {
                    "episode_name": ep_name,
                    "task_name": ep_rec["task_name"],
                    "seed": ep_rec["seed"],
                    "track": "inplace_recovery",
                    "t_start": t_now,
                    "upstream_feasibility": feas,
                    "skipped": True,
                    "unrecoverable_verified_in_sim": False,
                    "termination_reason": "skipped_unrecoverable_by_inspector_gate",
                    "hard_gate_passed": False,
                    "pass1_check_success": False,
                    "pass2_check_success": False,
                    "exploration_action_ops": 0,
                    "clean_steps": 0,
                    "recorded_frames": 0,
                    "total_tokens": {"prompt": 0, "completion": 0, "total": 0},
                    "total_wall_sec": 0.0,
                }
                (out_t2 / "result.json").write_text(
                    json.dumps(skip_res, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"[Track 2 SKIP] {ep_name} | upstream_feasibility=unrecoverable @ t_now={t_now} (strict gate)", flush=True)
                summary_entries.append(skip_res)
            else:
                pri = 0 if feas == "uncertain" else 1
                runnable_jobs.append((pri, "inplace_recovery", ep_rec))

        if "causal_prevention" in tracks_set:
            prev_t1 = _load_resumable(ep_name, "causal_prevention")
            if prev_t1 is not None:
                resumed_count += 1
                summary_entries.append(prev_t1)
            else:
                runnable_jobs.append((2, "causal_prevention", ep_rec))

    if resume:
        print(f"[RUABatch] Resume enabled: skipped {resumed_count} completed job(s), {len(runnable_jobs)} remaining.", flush=True)

    worker_urls: List[str] = []
    if runnable_jobs:
        worker_urls = _resolve_worker_urls(
            sim_url=sim_url,
            sim_urls=sim_urls,
            workers_json_path=workers_json_path,
            expected_rua_pkg="etude.rua_repair.causal_prevention",
        )
    num_workers = len(worker_urls)
    if runnable_jobs:
        print(f"[RUABatch] Launching true end-to-end concurrent pool with {num_workers} SimServer worker(s) (NO API lock).", flush=True)

    runnable_jobs.sort(key=lambda x: (x[0], x[2]["episode_name"]))
    api_keys = load_rua_api_keys(api_keys_path) if api_keys_path is not None else ()
    if api_keys:
        print(f"[RUABatch] Loaded {len(api_keys)} rotated API keys from {api_keys_path}", flush=True)
    pending = RUAJobQueue(runnable_jobs, api_keys, output_dir / "api_dispatch.jsonl")

    worker_queue: queue.Queue[str] = queue.Queue()
    for u in worker_urls:
        worker_queue.put(u)
    summary_lock = threading.Lock()
    sum_path = output_dir / "rua_summary.json"
    existing_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if sum_path.exists():
        try:
            old = json.loads(sum_path.read_text(encoding="utf-8"))
            for r in old.get("results", []):
                existing_by_key[(r["episode_name"], r["track"])] = r
        except Exception:
            pass
    for r in summary_entries:
        existing_by_key[(r["episode_name"], r["track"])] = r

    def _flush_summary() -> Dict[str, Any]:
        batch_wall_sec = round(time.perf_counter() - t_batch0, 2)
        merged = sorted(existing_by_key.values(), key=lambda x: (x["track"], x["episode_name"]))
        t1_list = [r for r in merged if r["track"] == "causal_prevention"]
        t2_list = [r for r in merged if r["track"] == "inplace_recovery"]
        sum_individual_wall = round(sum(float(r.get("total_wall_sec", 0.0) or 0.0) for r in merged), 2)
        summary_out = {
            "rua_pkg": "etude.rua_repair.causal_prevention",
            "model": model,
            "worker_urls": worker_urls,
            "num_workers": num_workers,
            "save_freq": save_freq,
            "max_action_ops": max_action_ops,
            "max_total_turns": max_total_turns,
            "batch_wall_sec": batch_wall_sec,
            "sum_individual_wall_sec": sum_individual_wall,
            "concurrency_speedup": round(sum_individual_wall / max(batch_wall_sec, 0.01), 2),
            "track1_total": len(t1_list),
            "track1_passed": sum(1 for r in t1_list if r.get("hard_gate_passed")),
            "track2_total": len(t2_list),
            "track2_skipped": sum(1 for r in t2_list if r.get("skipped")),
            "track2_attempted": sum(1 for r in t2_list if not r.get("skipped")),
            "track2_passed": sum(1 for r in t2_list if r.get("hard_gate_passed")),
            "results": merged,
        }
        tmp_path = sum_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(sum_path)
        return summary_out

    def _execute_job(job: Tuple[int, str, Dict[str, Any]], api_key: Optional[RUAApiKey]) -> Dict[str, Any]:
        _, track, ep_rec = job
        ep_name = ep_rec["episode_name"]
        ep_dir = _resolve_episode_dir(rollout_dirs, ep_name, str(ep_rec.get("task_name") or ""))
        cp = ep_rec.get("causal_path") or {}
        rp = ep_rec.get("recovery_path") or {}
        raw_t_cause = cp.get("t_cause")
        t_cause = int(raw_t_cause) if raw_t_cause is not None and not isinstance(raw_t_cause, bool) else None
        raw_t_now = ep_rec.get("t_now")
        t_now = int(raw_t_now) if raw_t_now is not None and not isinstance(raw_t_now, bool) else None
        feas = str(rp.get("recovery_feasibility", "uncertain"))
        insp_valid = bool((ep_rec.get("_validation") or {}).get("all_valid", True))

        w_url = worker_queue.get()
        w_port = w_url.rsplit(":", 1)[-1]
        ep_short = ep_name.split("_seed")[0]
        t_short = "T1" if track == "causal_prevention" else "T2"
        prefix = f"[W:{w_port}|{ep_short}:{t_short}] "
        try:
            diagnostics = (
                RUAApiDiagnostics(output_dir / ep_name / track / "api_errors.jsonl", api_key)
                if api_key is not None
                else None
            )
            agent = PrivilegedRUAAgent(
                api_config_path=api_config_path,
                sim_url=w_url,
                model_override=model,
                max_tokens=max_tokens,
                max_action_ops=max_action_ops,
                max_total_turns=max_total_turns,
                log_prefix=prefix,
                api_diagnostics=diagnostics,
            )

            if track == "causal_prevention":
                if t_cause is None:
                    raise ValueError(f"Missing causal_path.t_cause for {ep_name}")
                t_start_1 = max(0, t_cause - _CAUSAL_INITIAL_LEAD)
                out_t1 = output_dir / ep_name / "causal_prevention"
                print(f"{prefix}START t_cause={t_cause} -> t_start={t_start_1}", flush=True)
                res1 = agent.rescue_single_attempt(
                    episode_dir=ep_dir,
                    out_dir=out_t1,
                    track="causal_prevention",
                    t_start=t_start_1,
                    inspector_diagnosis=ep_rec,
                    save_freq=save_freq,
                )
                retried = False
                first_attempt_summary = None
                if not res1["hard_gate_passed"]:
                    t_start_retry = max(0, t_cause - _CAUSAL_RETRY_LEAD)
                    if t_start_retry != t_start_1:
                        retried = True
                        first_attempt_summary = {
                            "t_start": t_start_1,
                            "termination_reason": res1["termination_reason"],
                            "exploration_action_ops": res1["exploration_action_ops"],
                            "pass1_check_success": res1["pass1_check_success"],
                            "pass2_check_success": res1["pass2_check_success"],
                            "total_tokens": res1["total_tokens"],
                            "total_wall_sec": res1["total_wall_sec"],
                        }
                        att1_dir = out_t1 / f"attempt1_minus{_CAUSAL_INITIAL_LEAD}"
                        att1_dir.mkdir(parents=True, exist_ok=True)
                        for fname in ("result.json", "conversation_trace.json", "observations"):
                            src_f = out_t1 / fname
                            if src_f.is_dir():
                                shutil.copytree(src_f, att1_dir / fname, dirs_exist_ok=True)
                            elif src_f.is_file():
                                shutil.copy2(src_f, att1_dir / fname)
                        print(
                            f"{prefix}RETRY attempt 1 failed ({res1['termination_reason']}); "
                            f"retrying at t_start={t_start_retry} (t_cause-{_CAUSAL_RETRY_LEAD})",
                            flush=True,
                        )
                        res1 = agent.rescue_single_attempt(
                            episode_dir=ep_dir,
                            out_dir=out_t1,
                            track="causal_prevention",
                            t_start=t_start_retry,
                            inspector_diagnosis=ep_rec,
                            save_freq=save_freq,
                        )
                res1["t_cause_upstream"] = t_cause
                res1[f"retried_minus{_CAUSAL_RETRY_LEAD}"] = retried
                res1["inspector_validation_ok"] = insp_valid
                res1["worker_url"] = w_url
                if api_key is not None:
                    res1["api_key_alias"] = api_key.alias
                if first_attempt_summary is not None:
                    res1["attempt1_summary"] = first_attempt_summary
                (out_t1 / "result.json").write_text(json.dumps(res1, indent=2, ensure_ascii=False), encoding="utf-8")
                print(
                    f"{prefix}DONE | t_start={res1['t_start']} (retry={retried}) | "
                    f"explore={res1['exploration_action_ops']} -> clean={res1['clean_steps']} | "
                    f"rb={res1['explicit_rollbacks']}+{res1['auto_plan_rollbacks']} | "
                    f"P1={res1['pass1_check_success']} P2={res1['pass2_check_success']} GATE={res1['hard_gate_passed']} | "
                    f"frames={res1['recorded_frames']} | wall={res1['total_wall_sec']}s",
                    flush=True,
                )
                return res1

            if t_now is None:
                raise ValueError(f"Missing t_now for {ep_name}")
            out_t2 = output_dir / ep_name / "inplace_recovery"
            out_t2.mkdir(parents=True, exist_ok=True)
            print(f"{prefix}START feas={feas} -> t_start=t_now={t_now}", flush=True)
            n_attempts = max(1, int(max_inplace_retries))
            res2: Dict[str, Any] = {}
            for att in range(1, n_attempts + 1):
                res2 = agent.rescue_single_attempt(
                    episode_dir=ep_dir,
                    out_dir=out_t2,
                    track="inplace_recovery",
                    t_start=t_now,
                    inspector_diagnosis=ep_rec,
                    save_freq=save_freq,
                    verify_unrecoverable_gate=bool(verify_unrecoverable and feas == "unrecoverable"),
                )
                if res2.get("skipped"):
                    break
                retryable = res2.get("termination_reason") in (
                    "repeated_reasoning_truncation",
                    "pass2_hard_gate_failed",
                )
                if res2.get("hard_gate_passed") or (not retryable) or att >= n_attempts:
                    break
                att_dir = out_t2 / f"attempt{att}"
                att_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("result.json", "conversation_trace.json", "observations"):
                    src_f = out_t2 / fname
                    if src_f.is_dir():
                        shutil.copytree(src_f, att_dir / fname, dirs_exist_ok=True)
                    elif src_f.is_file():
                        shutil.copy2(src_f, att_dir / fname)
                print(
                    f"{prefix}RETRY inplace attempt {att}/{n_attempts} failed ({res2.get('termination_reason')}); retrying at t_now={t_now}",
                    flush=True,
                )
            res2["upstream_feasibility"] = feas
            res2.setdefault("skipped", False)
            res2["inspector_validation_ok"] = insp_valid
            res2["worker_url"] = w_url
            if api_key is not None:
                res2["api_key_alias"] = api_key.alias
            (out_t2 / "result.json").write_text(json.dumps(res2, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"{prefix}DONE | feas={feas} | explore={res2['exploration_action_ops']} -> clean={res2['clean_steps']} | "
                f"rb={res2['explicit_rollbacks']}+{res2['auto_plan_rollbacks']} | "
                f"P1={res2['pass1_check_success']} P2={res2['pass2_check_success']} GATE={res2['hard_gate_passed']} | "
                f"frames={res2['recorded_frames']} | wall={res2['total_wall_sec']}s | reason={res2['termination_reason']}",
                flush=True,
            )
            return res2
        finally:
            worker_queue.put(w_url)

    print(f"[RUABatch] Dispatching {len(runnable_jobs)} runnable jobs across {num_workers} concurrent workers...", flush=True)

    def _run_next_job() -> Dict[str, Any]:
        job, api_key = pending.take()
        try:
            return _execute_job(job, api_key)
        except (RuntimeError, requests.RequestException, KeyError, TypeError, ValueError, FileNotFoundError) as exc:
            _, track, record = job
            res = {
                "episode_name": record["episode_name"], "task_name": record["task_name"],
                "seed": record["seed"], "track": track, "model": model,
                "termination_reason": "execution_error", "error": str(exc),
                "hard_gate_passed": False, "clean_steps": 0, "recorded_frames": 0,
            }
            path = output_dir / res["episode_name"] / track / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[RUABatch] {res['episode_name']} {track} execution error: {exc}", flush=True)
            return res

    completed_now = 0
    if runnable_jobs:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(_run_next_job) for _ in runnable_jobs]
            for fut in as_completed(futures):
                res = fut.result()
                with summary_lock:
                    completed_now += 1
                    summary_entries.append(res)
                    existing_by_key[(res["episode_name"], res["track"])] = res
                    snap = _flush_summary()
                print(
                    f"[RUABatch PROGRESS] run={completed_now}/{len(runnable_jobs)} (resumed={resumed_count}) | "
                    f"Track1={snap['track1_passed']}/{snap['track1_total']} | wall={snap['batch_wall_sec']}s",
                    flush=True,
                )

    summary_out = _flush_summary()
    batch_wall_sec = summary_out["batch_wall_sec"]
    sum_individual_wall = summary_out["sum_individual_wall_sec"]
    print(
        f"\n[RUABatch DONE] Track1={summary_out['track1_passed']}/{summary_out['track1_total']} | "
        f"Track2={summary_out['track2_passed']}/{summary_out['track2_attempted']} "
        f"(skipped={summary_out['track2_skipped']}) | batch_wall={batch_wall_sec}s "
        f"(sum_wall={sum_individual_wall}s, speedup={summary_out['concurrency_speedup']}x) | summary={sum_path}",
        flush=True,
    )
    return summary_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Task-Agnostic Privileged RUA Causal Prevention Runner (Track 1)")
    parser.add_argument("--rollout-dir", nargs="+", required=True, help="One or more rollout root directories")
    parser.add_argument("--inspector-summary", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--sim-url", type=str, default="http://127.0.0.1:18102")
    parser.add_argument("--sim-urls", nargs="+", default=None)
    parser.add_argument("--workers-json", type=str, default=str(ETUDE_ROOT / "outputs/sim_workers.json"))
    parser.add_argument("--api-config", type=str, default=str(ETUDE_ROOT / "configs/api.yaml"))
    parser.add_argument("--api-keys", type=Path, default=None, help="Private file with numbered API keys rotated in dequeue order")
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-action-ops", type=int, default=30)
    parser.add_argument("--max-total-turns", type=int, default=60)
    parser.add_argument("--save-freq", type=int, default=15)
    parser.add_argument("--episodes", nargs="+", default=None)
    parser.add_argument("--tracks", nargs="+", default=["causal_prevention"])
    parser.add_argument(
        "--no-verify-unrecoverable",
        action="store_false",
        dest="verify_unrecoverable",
        default=True,
        help="Enforce strict Inspector unrecoverable skip gate without verifying in simulator.",
    )
    parser.add_argument("--max-inplace-retries", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip episodes/tracks that already have a completed non-error result.json in output_dir.",
    )
    args = parser.parse_args()

    run_batch(
        rollout_dir=[Path(p) for p in args.rollout_dir],
        inspector_summary_path=Path(args.inspector_summary),
        output_dir=Path(args.output_dir),
        sim_url=args.sim_url,
        sim_urls=args.sim_urls,
        workers_json_path=Path(args.workers_json) if args.workers_json else None,
        api_config_path=Path(args.api_config),
        api_keys_path=args.api_keys,
        model=args.model,
        max_tokens=args.max_tokens,
        max_action_ops=args.max_action_ops,
        max_total_turns=args.max_total_turns,
        save_freq=args.save_freq,
        episodes=args.episodes,
        tracks=args.tracks,
        verify_unrecoverable=args.verify_unrecoverable,
        max_inplace_retries=args.max_inplace_retries,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
