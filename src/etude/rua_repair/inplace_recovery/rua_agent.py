"""Clean In-Place Recovery RUA Agent: Persistent Trajectory Tree + Two-Phase Refinement.

Takes over exclusively at `t_now` (or `total_steps` fallback if unalarmed), gates
physically unrecoverable off-table states from live `scene_state`, records every
executed action in `trajectory_tree.json`, supports `checkout_node` / `list_tree` /
`submit_trajectory`, and guarantees Pass 2 clean recording via a zero-waste fallback.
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
from .trajectory_tree import TrajectoryTree

ETUDE_ROOT = Path(__file__).resolve().parents[4]
_ROBOT_ACTION_TOOLS = frozenset({
    "grasp_object",
    "place_object",
    "move_by_displacement",
    "move_to_pose",
    "set_gripper",
    "back_to_origin",
})
_READ_TOOLS = frozenset({"get_scene_state", "get_object_details", "compute_geometry", "list_tree"})
_MAX_RETRY_WAIT_S = 300.0


def _norm_key(v: Any) -> Any:
    if isinstance(v, bool) or v is None or isinstance(v, (str, int)):
        return v
    if isinstance(v, float):
        r = round(v, 5)
        return 0.0 if r == 0.0 else r
    if isinstance(v, dict):
        return {str(k): _norm_key(val) for k, val in sorted(v.items()) if val is not None}
    if isinstance(v, (list, tuple)):
        return [_norm_key(x) for x in v]
    return str(v)


def _canonical_action_key(tool_name: str, args: Dict[str, Any]) -> str:
    return json.dumps([tool_name, _norm_key(args)], sort_keys=True, separators=(",", ":"))


def _evaluate_completion(state: Optional[Dict[str, Any]]) -> Tuple[bool, bool, bool, bool]:
    """Return (raw_ok, accepted, settled, grippers_clear)."""
    if not isinstance(state, dict):
        return False, False, False, False
    raw_ok = bool(state.get("check_success", False))
    settled = bool(state.get("settled_check_success", False))
    clear = bool(state.get("grippers_clear_of_objects", False))
    return raw_ok, bool(raw_ok and settled and clear), settled, clear


def _check_physical_unrecoverable(state: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    """Skip ONLY if live privileged scene_state proves a dynamic task object fell off the tabletop."""
    if not isinstance(state, dict):
        return False, "No scene state available."
    table_z = float(state.get("table_surface_z", 0.74) or 0.74)
    bounds = state.get("tabletop_bounds") or {}
    min_xy, max_xy = bounds.get("min_xy"), bounds.get("max_xy")
    reasons: List[str] = []
    for oid, obj in (state.get("objects") or {}).items():
        if obj.get("is_dynamic") is False:
            continue
        pose = obj.get("pose_xyz_wxyz") or []
        if len(pose) < 3:
            continue
        x, y, z = float(pose[0]), float(pose[1]), float(pose[2])
        contacts = obj.get("contacts") or {}
        supported = bool(contacts.get("table") or contacts.get("left_gripper") or contacts.get("right_gripper"))
        dxyz = float(obj.get("delta_xyz_from_init") or 0.0)
        if z < table_z - 0.15:
            reasons.append(f"{oid} fell below tabletop (z={z:.3f} < {table_z - 0.15:.3f})")
        elif (
            isinstance(min_xy, list)
            and isinstance(max_xy, list)
            and len(min_xy) >= 2
            and len(max_xy) >= 2
            and (not supported)
            and dxyz > 0.02
            and (
                x < float(min_xy[0]) - 0.05
                or x > float(max_xy[0]) + 0.05
                or y < float(min_xy[1]) - 0.05
                or y > float(max_xy[1]) + 0.05
            )
        ):
            reasons.append(f"{oid} is unsupported outside tabletop bounds (xy=[{x:.3f},{y:.3f}])")
    if reasons:
        return True, "; ".join(reasons)
    return False, "All dynamic objects remain on or within tabletop bounds."


def _compact_scene_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    objs = state.get("objects") or {}
    robot = state.get("robot") or {}
    return {
        "check_success": bool(state.get("check_success", False)),
        "settled_check_success": bool(state.get("settled_check_success", False)),
        "grippers_clear_of_objects": bool(state.get("grippers_clear_of_objects", False)),
        "object_positions": {
            oid: [round(float(v), 4) for v in obj["pose_xyz_wxyz"][:3]]
            for oid, obj in objs.items()
            if isinstance(obj.get("pose_xyz_wxyz"), list) and len(obj["pose_xyz_wxyz"]) >= 3
        },
        "up_z_vs_init": {
            oid: obj["up_z_vs_init"] for oid, obj in objs.items() if obj.get("up_z_vs_init") is not None
        },
        "grasped": {
            arm: (robot.get(arm) or {}).get("grasped_objects", [])
            for arm in ("left", "right")
            if (robot.get(arm) or {}).get("grasped_objects")
        },
        **({"idle_closed_grippers": state["idle_closed_grippers"]} if state.get("idle_closed_grippers") else {}),
        "active_contacts": state.get("active_contacts", []),
    }


def _compute_object_deltas(
    prev_state: Optional[Dict[str, Any]],
    new_state: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(prev_state, dict) or not isinstance(new_state, dict):
        return {}
    prev_objs = prev_state.get("objects") or {}
    new_objs = new_state.get("objects") or {}
    deltas: Dict[str, Any] = {}
    for oid, nobj in new_objs.items():
        pobj = prev_objs.get(oid)
        if not isinstance(pobj, dict):
            continue
        pp, np_ = pobj.get("pose_xyz_wxyz") or [], nobj.get("pose_xyz_wxyz") or []
        if len(pp) < 3 or len(np_) < 3:
            continue
        dx, dy, dz = float(np_[0]) - float(pp[0]), float(np_[1]) - float(pp[1]), float(np_[2]) - float(pp[2])
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        pup, nup = pobj.get("up_z_vs_init"), nobj.get("up_z_vs_init")
        up_chg = pup is not None and nup is not None and abs(float(nup) - float(pup)) >= 0.05
        if dist >= 0.005 or up_chg:
            entry: Dict[str, Any] = {
                "dxyz": [round(dx, 4), round(dy, 4), round(dz, 4)],
                "dist_m": round(dist, 4),
            }
            if pup is not None and nup is not None:
                entry["up_z"] = [round(float(pup), 3), round(float(nup), 3)]
            deltas[oid] = entry
    return deltas


def _compact_tool_payload(result: Dict[str, Any], tool_name: str) -> Dict[str, Any]:
    keep = (
        "ok", "error", "node_id", "parent_id", "active_node", "lineage", "checked_out_node",
        "check_success", "settled_check_success", "grippers_clear_of_objects",
        "object_deltas", "collateral_object_moved", "duplicate_attempt_warning", "branch_hint",
        "tree_status", "solve_notice", "grasp_contact", "grasped",
        "lift_delta_z_m", "object_id", "arm", "reachable", "num_feasible",
    )
    out: Dict[str, Any] = {k: result[k] for k in keep if k in result}
    if isinstance(result.get("scene_state"), dict):
        out["scene_state"] = _compact_scene_summary(result["scene_state"])
    if tool_name == "get_object_details":
        for key in ("functional_points", "target_points"):
            pts = result.get(key)
            if isinstance(pts, list):
                out[key] = [{"id": p.get("id"), "description": p.get("description", "")} for p in pts]
        if isinstance(result.get("contact_points"), list):
            out["contact_points_count"] = len(result["contact_points"])
    out["compacted"] = True
    return out


def _build_request_messages(
    messages: List[Dict[str, Any]],
    tool_entries: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Simple, predictable context compaction: keep Turn 0 + latest 2 image turns + latest 4 non-image turns."""
    img_indices = [e["msg_idx"] for e in tool_entries if e["has_image"]]
    keep_indices = set(img_indices[-2:])
    non_img = [e["msg_idx"] for e in tool_entries if not e["has_image"]]
    keep_indices.update(non_img[-4:])

    req = list(messages)
    compacted = 0
    for e in tool_entries:
        idx = e["msg_idx"]
        if idx not in keep_indices:
            req[idx] = {**req[idx], "content": json.dumps(_compact_tool_payload(e["result"], e["tool_name"]), ensure_ascii=False)}
            compacted += 1

    images = sum(
        item.get("type") == "image_url"
        for msg in req if isinstance(msg.get("content"), list)
        for item in msg["content"]
    )
    return req, {"images": images, "compacted_tool_results": compacted}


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

    def reset_episode(self, task_name: str, seed: int, executed_actions: List[List[float]], t_start: int) -> Dict[str, Any]:
        return self._post("/reset_episode", {
            "task_name": task_name, "seed": int(seed),
            "executed_actions": executed_actions, "t_start": int(t_start),
        })

    def scene_state(self, include_image: bool = True) -> Dict[str, Any]:
        return self._post("/scene_state", {"include_image": bool(include_image)})

    def object_details(self, object_id: str) -> Dict[str, Any]:
        return self._post("/object_details", {"object_id": str(object_id)})

    def compute_geometry(self, op: str, params: Dict[str, Any]) -> Dict[str, Any]:
        return self._post("/compute_geometry", {"op": str(op), "params": params})

    def exec_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        return self._post("/exec_tool", {"tool_name": str(tool_name), "args": args})

    def checkout_node(self, node_id: int, restore_physics: bool = True) -> Dict[str, Any]:
        return self.exec_tool("checkout_node", {"node_id": int(node_id), "restore_physics": bool(restore_physics)})

    def record_clean(
        self,
        save_freq: int,
        save_traj_path: str,
        preview_video_path: str,
        base_video_path: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._post("/record_clean", {
            "save_freq": int(save_freq),
            "save_traj_path": str(save_traj_path),
            "preview_video_path": str(preview_video_path),
            "base_video_path": str(base_video_path),
            "metadata": metadata,
        })


class InplaceRecoveryAgent:
    """Two-Phase Trajectory-Tree VLM recovery agent backed by SimServerClient."""

    def __init__(
        self,
        api_config_path: Path,
        sim_url: str = "http://127.0.0.1:18102",
        model_override: str = "deepseek-flash",
        max_tokens: int = 16384,
        max_action_ops: int = 30,
        max_total_turns: int = 60,
        max_total_truncations: int = 6,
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
        self.max_total_truncations = int(max_total_truncations)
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
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_err: Optional[Exception] = None
        diagnostics = self.api_diagnostics

        for attempt in range(1, self.max_retries + 1):
            if diagnostics:
                diagnostics.key.wait()
            t0 = time.perf_counter()
            response = None
            try:
                with requests.post(endpoint, headers=headers, json=payload, timeout=(20, 240), stream=True) as resp:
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
                                idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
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
                return ({
                    "content": "".join(content_parts) or None,
                    "reasoning_content": "".join(reasoning_parts) or None,
                    "tool_calls": tool_calls or None,
                    "finish_reason": finish_reason,
                    "usage": usage,
                }, latency)
            except Exception as exc:
                if _is_non_retryable_http_error(exc):
                    raise
                last_err = exc
                retry_after = float(getattr(exc, "retry_after_s", 0.0) or 0.0)
                if retry_after > _MAX_RETRY_WAIT_S:
                    raise RuntimeError(f"RUA VLM gateway retry_after_s={retry_after:.0f}s exceeds cap") from exc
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
                    f"  {self.log_prefix}[API retry {attempt}/{self.max_retries}] model={self.model} err={exc} (sleep {wait:.1f}s)",
                    flush=True,
                )
                if attempt < self.max_retries:
                    time.sleep(wait)
        raise RuntimeError(f"RUA VLM API failed after {self.max_retries} attempts: {last_err}")

    def recover_episode(
        self,
        episode_dir: Path,
        out_dir: Path,
        t_now: Optional[int],
        save_freq: int = 15,
    ) -> Dict[str, Any]:
        """Run Pass 1 (Trajectory Tree + Two-Phase Refine) + Pass 2 (Clean Recording) at `t_now`."""
        episode_dir = Path(episode_dir).resolve()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        stale_obs = out_dir / "observations"
        if stale_obs.is_dir():
            shutil.rmtree(stale_obs)
        for fname in ("rescue_traj.pt", "rescue_preview.mp4", "trajectory_tree.json"):
            p = out_dir / fname
            if p.is_file():
                p.unlink()

        trace = torch.load(episode_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
        task_name = str(trace["task_name"])
        seed = int(trace["seed"])
        instruction = str(trace["instruction"])
        executed_actions = [list(map(float, row)) for row in trace["executed_actions"]]
        requested_t_start = int(t_now) if t_now is not None else len(executed_actions)

        t_wall0 = time.perf_counter()
        reset_res = self.sim.reset_episode(
            task_name=task_name,
            seed=seed,
            executed_actions=executed_actions,
            t_start=requested_t_start,
        )
        actual_t_start = int(reset_res.get("t_start", requested_t_start))
        init_img_b64 = reset_res.pop("head_rgb_b64", None)
        init_state = reset_res["scene_state"]
        task_full_desc = str(reset_res.get("task_full_description") or "").strip()

        # Physical unrecoverable gate strictly from live privileged scene_state at t_now
        phys_unrec, phys_reason = _check_physical_unrecoverable(init_state)
        if phys_unrec:
            skip_res: Dict[str, Any] = {
                "episode_name": episode_dir.name,
                "task_name": task_name,
                "seed": seed,
                "instruction": instruction,
                "track": "inplace_recovery",
                "t_start": actual_t_start,
                "model": self.model,
                "skipped": True,
                "unrecoverable_verified_in_sim": True,
                "unrecoverable_evidence": phys_reason,
                "termination_reason": "skipped_unrecoverable_physical_gate",
                "hard_gate_passed": False,
                "pass1_check_success": False,
                "pass2_check_success": False,
                "turns_used": 0,
                "exploration_action_ops": 0,
                "tree_nodes": 1,
                "checkout_calls": 0,
                "solved_nodes": [],
                "best_solved_node": None,
                "submitted_node": None,
                "submission_mode": "none",
                "clean_steps": 0,
                "recorded_frames": 0,
                "total_tokens": {"prompt": 0, "completion": 0, "total": 0},
                "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
            }
            (out_dir / "result.json").write_text(json.dumps(skip_res, indent=2, ensure_ascii=False), encoding="utf-8")
            return skip_res

        tree_path = out_dir / "trajectory_tree.json"
        tree = TrajectoryTree(
            path=tree_path,
            origin={
                "episode_name": episode_dir.name,
                "task_name": task_name,
                "seed": seed,
                "t_start": actual_t_start,
                "instruction": instruction,
                "task_full_description": task_full_desc,
                "physical_gate_note": phys_reason,
            },
            init_state=init_state,
        )

        def archive_image(filename: str, encoded: Optional[str]) -> Optional[str]:
            if not encoded:
                return None
            img_dir = out_dir / "observations"
            img_dir.mkdir(exist_ok=True)
            path = img_dir / filename
            path.write_bytes(base64.b64decode(encoded))
            return str(path.relative_to(out_dir))

        raw_init_ok, init_accepted, init_settled, init_clear = _evaluate_completion(init_state)
        desc_line = f"- Canonical task description: \"{task_full_desc}\"\n" if task_full_desc else ""
        init_note = (
            f"- Note: raw `check_success` is True at takeover, but `settled_check_success={init_settled}`, "
            f"`grippers_clear_of_objects={init_clear}` — release/retreat any touching gripper to stabilize.\n"
            if (raw_init_ok and not init_accepted)
            else ""
        )
        turn0_text = (
            f"## In-Place Recovery Setup\n"
            f"- Task: `{task_name}` (seed={seed}, takeover step `t_now={actual_t_start}`)\n"
            f"- Instruction: \"{instruction}\"\n"
            f"{desc_line}"
            f"- Budget: **{self.max_action_ops}** physical/checkout actions, **{self.max_total_turns}** total turns.\n"
            f"- Active Trajectory Tree node: `0` (root takeover state `t_now`).\n"
            f"- Live head-camera image and ground-truth `scene_state` are attached below.\n"
            f"{init_note}\n"
            f"## Live Privileged Scene State (Node 0)\n"
            f"```json\n{json.dumps(init_state, indent=2)}\n```\n\n"
            f"Inspect `get_object_details` for relevant objects, recover the task cleanly, refine if helpful via `checkout_node`, and call `submit_trajectory(node_id)` when satisfied."
        )

        turn0_blocks: List[Dict[str, Any]] = []
        if init_img_b64:
            turn0_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{init_img_b64}"}})
        turn0_blocks.append({"type": "text", "text": turn0_text})

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": RUA_SYSTEM_PROMPT},
            {"role": "user", "content": turn0_blocks},
        ]
        tool_entries: List[Dict[str, Any]] = []
        trace_turns: List[Dict[str, Any]] = [{
            "turn": 0,
            "role": "user_takeover_init",
            "t_start": actual_t_start,
            "reset_timings": {
                "setup_sec": reset_res.get("setup_sec"),
                "replay_sec": reset_res.get("replay_sec"),
                "s0_capture_ms": reset_res.get("s0_capture_ms"),
            },
            "text": turn0_text,
            "image": archive_image("turn00_takeover.jpg", init_img_b64),
        }]

        last_scene_state: Dict[str, Any] = init_state
        action_ops_used = 0
        read_queries_used = 0
        checkout_calls = 0
        auto_rollback_count = 0
        truncated_turns = 0
        consecutive_trunc = 0
        turns_used = 0
        submitted_node: Optional[int] = None
        submission_mode = "none"
        declared_infeasible_reason: Optional[str] = None
        termination_reason = "budget_exhausted"
        total_tokens = {"prompt": 0, "completion": 0, "total": 0}
        total_api_sec = 0.0

        def add_tool_message(turn: int, tc_log: Dict[str, Any], result: Dict[str, Any], img_b64: Optional[str], tool_name: str) -> None:
            msg_idx = len(messages)
            content: Any = json.dumps(result, ensure_ascii=False)
            if img_b64:
                content = [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": content},
                ]
            messages.append({"role": "tool", "tool_call_id": tc_log["id"], "content": content})
            tool_entries.append({"msg_idx": msg_idx, "tool_name": tool_name, "result": result, "has_image": bool(img_b64)})
            tc_log["result"] = result
            tc_log["image"] = archive_image(f"turn{turn:02d}_tool{len(tool_entries):03d}.jpg", img_b64)

        try:
            if init_accepted:
                termination_reason = "already_succeeded_at_t_start"
            else:
                for turn_idx in range(1, self.max_total_turns + 1):
                    if submitted_node is not None or declared_infeasible_reason is not None:
                        break
                    if action_ops_used >= self.max_action_ops:
                        termination_reason = "action_budget_exhausted"
                        break
                    turns_used = turn_idx
                    turns_rem = f"{self.max_total_turns - turn_idx}/{self.max_total_turns}"

                    req_msgs, ctx_metrics = _build_request_messages(messages, tool_entries)
                    tool_choice = "required" if consecutive_trunc else "auto"
                    resp, latency = self._call_chat_stream(req_msgs, tool_choice=tool_choice, turn=turn_idx, t_start=actual_t_start)
                    total_api_sec += latency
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
                        "request_context": ctx_metrics,
                        "reasoning_content": resp.get("reasoning_content"),
                        "content": resp.get("content"),
                        "tool_calls": [],
                    }

                    if not tool_calls or fin_reason == "length":
                        if fin_reason == "length":
                            truncated_turns += 1
                            consecutive_trunc += 1
                            best = tree.best_solved()
                            best_hint = f" Solved node {best} is ready for `submit_trajectory(node_id={best})`." if best is not None else ""
                            nudge = (
                                f"Previous turn hit max_tokens — keep reasoning to 2–3 sentences and emit a tool call immediately "
                                f"(active_node={tree.active_node}, ops_left={self.max_action_ops - action_ops_used}, "
                                f"turns_left={turns_rem}, truncs={truncated_turns}/{self.max_total_truncations}).{best_hint}"
                            )
                            messages.append({"role": "assistant", "content": "[Truncated before tool call.]"})
                            messages.append({"role": "user", "content": nudge})
                            turn_rec["nudge"] = nudge
                            trace_turns.append(turn_rec)
                            print(
                                f"    {self.log_prefix}[Turn {turn_idx}] TRUNCATED ({latency:.1f}s) "
                                f"consec={consecutive_trunc}/3 total={truncated_turns}/{self.max_total_truncations}",
                                flush=True,
                            )
                            if truncated_turns >= self.max_total_truncations:
                                termination_reason = "truncation_limit_reached"
                                break
                            if consecutive_trunc >= 3:
                                termination_reason = "repeated_reasoning_truncation"
                                break
                            continue

                        consecutive_trunc = 0
                        messages.append({"role": "assistant", "content": resp.get("content") or ""})
                        best = tree.best_solved()
                        nudge = (
                            f"Solved node {best} is ready — call `submit_trajectory(node_id={best})` or `checkout_node(...)` to refine."
                            if best is not None
                            else f"Invoke a tool (ops_left={self.max_action_ops - action_ops_used}, turns_left={turns_rem}) or `declare_infeasible`."
                        )
                        messages.append({"role": "user", "content": nudge})
                        turn_rec["nudge"] = nudge
                        trace_turns.append(turn_rec)
                        continue

                    consecutive_trunc = 0
                    for idx, tc in enumerate(tool_calls):
                        if not tc.get("id"):
                            tc["id"] = f"call_{turn_idx}_{idx}"
                    messages.append({"role": "assistant", "content": resp.get("content"), "tool_calls": tool_calls})

                    prior_action_failed = False
                    turn_terminated = False
                    for idx, tc in enumerate(tool_calls):
                        tc_id = tc["id"]
                        fn_name = (tc.get("function") or {}).get("name", "")
                        raw_args = (tc.get("function") or {}).get("arguments", "{}")
                        if turn_terminated:
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"skipped": True})})
                            turn_rec["tool_calls"].append({"id": tc_id, "name": fn_name, "status": "skipped_after_termination"})
                            continue
                        try:
                            parsed_args = json.loads(raw_args) if raw_args else {}
                            if not isinstance(parsed_args, dict):
                                raise ValueError("Expected JSON object")
                        except Exception as exc:
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"Invalid JSON args: {exc}"})
                            turn_rec["tool_calls"].append({"id": tc_id, "name": fn_name, "status": "parse_error"})
                            continue

                        tc_log: Dict[str, Any] = {"id": tc_id, "name": fn_name, "args": parsed_args}

                        # --- Explicit submission ---
                        if fn_name == "submit_trajectory":
                            req_nid = parsed_args.get("node_id")
                            try:
                                nid_int = int(req_nid)
                            except (TypeError, ValueError):
                                nid_int = -1
                            if not tree.is_solved(nid_int) or nid_int <= 0:
                                err_payload = {
                                    "ok": False,
                                    "error": (
                                        f"Node {req_nid!r} is not a solved candidate. "
                                        f"Solved nodes: {tree.solved_nodes} (best={tree.best_solved()})."
                                    ),
                                    "tree_status": tree.compact_status(),
                                }
                                add_tool_message(turn_idx, tc_log, err_payload, None, fn_name)
                                tc_log["status"] = "invalid_submit"
                                turn_rec["tool_calls"].append(tc_log)
                                continue
                            submitted_node = nid_int
                            submission_mode = "explicit_submit"
                            termination_reason = "explicit_submit"
                            tree.mark_submitted(nid_int, mode=submission_mode)
                            ok_payload = {
                                "ok": True,
                                "submitted_node": nid_int,
                                "lineage": tree.lineage(nid_int),
                                "lineage_depth": tree.nodes[nid_int]["lineage_depth"],
                            }
                            add_tool_message(turn_idx, tc_log, ok_payload, None, fn_name)
                            tc_log["status"] = "submitted"
                            turn_rec["tool_calls"].append(tc_log)
                            turn_terminated = True
                            continue

                        # --- Honest infeasible declaration ---
                        if fn_name == "declare_infeasible":
                            if tree.best_solved() is not None:
                                best = tree.best_solved()
                                err_payload = {
                                    "ok": False,
                                    "error": f"Cannot declare infeasible: solved node {best} already exists! Call submit_trajectory(node_id={best}).",
                                    "tree_status": tree.compact_status(),
                                }
                                add_tool_message(turn_idx, tc_log, err_payload, None, fn_name)
                                tc_log["status"] = "rejected_already_solved"
                                turn_rec["tool_calls"].append(tc_log)
                                continue
                            declared_infeasible_reason = str(parsed_args.get("reason", "Declared infeasible."))
                            termination_reason = "declared_infeasible"
                            add_tool_message(turn_idx, tc_log, {"ok": True, "recorded": "declared_infeasible"}, None, fn_name)
                            tc_log["status"] = "declared_infeasible"
                            turn_rec["tool_calls"].append(tc_log)
                            turn_terminated = True
                            continue

                        # --- Read-only tools ---
                        if fn_name in _READ_TOOLS:
                            read_queries_used += 1
                            img_b64 = None
                            if fn_name == "list_tree":
                                sim_res = tree.list_view()
                            elif fn_name == "get_scene_state":
                                sim_res = self.sim.scene_state(include_image=True)
                                img_b64 = sim_res.pop("head_rgb_b64", None)
                                if isinstance(sim_res.get("scene_state"), dict):
                                    last_scene_state = sim_res["scene_state"]
                            elif fn_name == "get_object_details":
                                sim_res = self.sim.object_details(str(parsed_args.get("object_id", "")))
                                img_b64 = sim_res.pop("head_rgb_b64", None)
                            else:
                                sim_res = self.sim.compute_geometry(
                                    op=str(parsed_args.get("op", "")),
                                    params=parsed_args.get("params") or {},
                                )
                                img_b64 = sim_res.pop("head_rgb_b64", None)
                            sim_res["turns_remaining"] = turns_rem
                            add_tool_message(turn_idx, tc_log, sim_res, img_b64, fn_name)
                            tc_log["status"] = "error" if ("error" in sim_res) else "ok"
                            turn_rec["tool_calls"].append(tc_log)
                            continue

                        # --- Trajectory Tree Checkout ---
                        if fn_name == "checkout_node":
                            if action_ops_used >= self.max_action_ops:
                                add_tool_message(turn_idx, tc_log, {"ok": False, "error": "Action budget exhausted."}, None, fn_name)
                                tc_log["status"] = "budget_exhausted"
                                turn_rec["tool_calls"].append(tc_log)
                                continue
                            raw_nid = parsed_args.get("node_id")
                            sim_res = self.sim.exec_tool("checkout_node", {"node_id": raw_nid, "restore_physics": True})
                            img_b64 = sim_res.pop("head_rgb_b64", None)
                            if sim_res.get("ok"):
                                checkout_calls += 1
                                if not sim_res.get("already_at_node"):
                                    action_ops_used += 1
                                tree.record_checkout(int(sim_res["active_node"]), turn=turn_idx)
                                if isinstance(sim_res.get("scene_state"), dict):
                                    last_scene_state = sim_res["scene_state"]
                                prior_children = [
                                    {
                                        "node_id": n["id"],
                                        "tool": n["tool"],
                                        "args": n.get("args_brief"),
                                        "ok": n["ok"],
                                        "solved": n["solved"],
                                        **({"error": n["error"][:100]} if n.get("error") else {}),
                                    }
                                    for n in sorted(tree.nodes.values(), key=lambda x: x["id"])
                                    if n["parent"] == int(sim_res["active_node"])
                                ]
                                if prior_children:
                                    sim_res["already_tried_from_this_node"] = prior_children[-10:]
                            else:
                                prior_action_failed = True
                            sim_res["tree_status"] = tree.compact_status()
                            sim_res["action_budget_remaining"] = f"{self.max_action_ops - action_ops_used}/{self.max_action_ops}"
                            sim_res["turns_remaining"] = turns_rem
                            add_tool_message(turn_idx, tc_log, sim_res, img_b64, fn_name)
                            tc_log.update({"status": "ok" if sim_res.get("ok") else "failed", "active_node": tree.active_node})
                            turn_rec["tool_calls"].append(tc_log)
                            continue

                        # --- Physical Robot Actions ---
                        if fn_name in _ROBOT_ACTION_TOOLS:
                            if prior_action_failed:
                                add_tool_message(turn_idx, tc_log, {"ok": False, "skipped": True, "error": "Skipped after earlier failed action in same turn."}, None, fn_name)
                                tc_log["status"] = "skipped_after_failure"
                                turn_rec["tool_calls"].append(tc_log)
                                continue
                            if action_ops_used >= self.max_action_ops:
                                add_tool_message(turn_idx, tc_log, {"ok": False, "error": "Action budget exhausted."}, None, fn_name)
                                tc_log["status"] = "budget_exhausted"
                                turn_rec["tool_calls"].append(tc_log)
                                continue

                            prev_state = last_scene_state
                            parent_before = tree.active_node
                            act_key = _canonical_action_key(fn_name, parsed_args)
                            prior_dup = next(
                                (
                                    n for n in tree.nodes.values()
                                    if n["parent"] == parent_before
                                    and _canonical_action_key(n["tool"], n.get("args") or {}) == act_key
                                ),
                                None,
                            )
                            sim_res = self.sim.exec_tool(fn_name, parsed_args)
                            img_b64 = sim_res.pop("head_rgb_b64", None)

                            if sim_res.get("invalid_args"):
                                sim_res["tree_status"] = tree.compact_status()
                                sim_res["turns_remaining"] = turns_rem
                                add_tool_message(turn_idx, tc_log, sim_res, img_b64, fn_name)
                                tc_log["status"] = "invalid_args"
                                prior_action_failed = True
                                turn_rec["tool_calls"].append(tc_log)
                                continue

                            action_ops_used += 1
                            if sim_res.get("rolled_back"):
                                auto_rollback_count += 1
                            if not sim_res.get("ok"):
                                prior_action_failed = True

                            new_state = sim_res.get("scene_state") if isinstance(sim_res.get("scene_state"), dict) else None
                            deltas = _compute_object_deltas(prev_state, new_state) if sim_res.get("ok") else {}
                            raw_chk, accepted_chk, settled_chk, clear_chk = _evaluate_completion(new_state)
                            if new_state is not None:
                                last_scene_state = new_state

                            node_id = int(sim_res["node_id"])
                            parent_id = int(sim_res["parent_id"])
                            node_rec = tree.record_attempt(
                                node_id=node_id,
                                parent_id=parent_id,
                                turn=turn_idx,
                                tool=fn_name,
                                args=parsed_args,
                                ok=bool(sim_res.get("ok")),
                                check_success=raw_chk,
                                settled_check_success=settled_chk,
                                grippers_clear=clear_chk,
                                error=sim_res.get("error"),
                                object_deltas=deltas,
                                elapsed_sec=float(sim_res.get("elapsed_sec") or 0.0),
                                snapshot_summary=_compact_scene_summary(new_state) if (sim_res.get("ok") and new_state) else None,
                            )
                            if deltas:
                                sim_res["object_deltas"] = deltas
                                target_oid = parsed_args.get("object_id")
                                collateral = {
                                    oid: d for oid, d in deltas.items()
                                    if oid != target_oid and float(d.get("dist_m", 0.0)) >= 0.03
                                }
                                if collateral:
                                    sim_res["collateral_object_moved"] = {
                                        "objects": collateral,
                                        "hint": (
                                            f"Non-target object(s) {sorted(collateral.keys())} moved >=3cm during {fn_name}. "
                                            f"If this disturbed the scene, call checkout_node(node_id={parent_id}) instead of patching."
                                        ),
                                    }

                            if prior_dup is not None:
                                sim_res["duplicate_attempt_warning"] = (
                                    f"Exact duplicate of prior node {prior_dup['id']} from parent node {parent_id} "
                                    f"(prior ok={prior_dup['ok']}, err={prior_dup.get('error')}). "
                                    "Change parameters/candidate, switch arm, or checkout_node(...)."
                                )

                            if not sim_res.get("ok"):
                                sibling_fails = [
                                    n for n in tree.nodes.values()
                                    if n["parent"] == parent_id and not n["ok"]
                                ]
                                if len(sibling_fails) >= 2:
                                    failed_arms = sorted({
                                        str((n.get("args") or {}).get("arm", "")).lower()
                                        for n in sibling_fails
                                        if str((n.get("args") or {}).get("arm", "")).lower() in ("left", "right")
                                    })
                                    opts: List[str] = []
                                    if len(failed_arms) == 1:
                                        other_arm = "right" if failed_arms[0] == "left" else "left"
                                        opts.append(f"try `{other_arm}` arm (or `arm='auto'`)")
                                    if fn_name == "grasp_object":
                                        opts.append("try `propose_pull_closer` if near reach limit")
                                    if fn_name == "place_object":
                                        opts.append("try `propose_reorient_handover` or adjust `dis`/`pre_dis`")
                                    if parent_id > 0:
                                        opts.append(f"`checkout_node` to an earlier node (lineage {tree.lineage(parent_id)})")
                                    sim_res["branch_hint"] = (
                                        f"{len(sibling_fails)} failed attempts from Node {parent_id}. "
                                        + ("Untried options: " + "; ".join(opts) + "." if opts else "Switch strategy or call `list_tree()`.")
                                    )

                            if node_rec["solved"]:
                                best = tree.best_solved()
                                best_depth = tree.nodes[best]["lineage_depth"] if best is not None else node_rec["lineage_depth"]
                                sim_res["solve_notice"] = (
                                    f"Node {node_id} reached settled, gripper-clear success in {node_rec['lineage_depth']} step(s)! "
                                    f"Best solved candidate: node {best} ({best_depth} step(s), lineage {tree.lineage(best)}). "
                                    f"Call submit_trajectory(node_id={best}) if clean, OR checkout_node(...) to derive a shorter/smoother branch and submit that."
                                )
                            elif sim_res.get("ok") and raw_chk and not accepted_chk:
                                sim_res["solve_notice"] = (
                                    f"Raw check_success is True at Node {node_id}, but settled_check_success={settled_chk}, "
                                    f"grippers_clear_of_objects={clear_chk}. Open/retreat locally until both are True."
                                )

                            sim_res["tree_status"] = tree.compact_status()
                            sim_res["action_budget_remaining"] = f"{self.max_action_ops - action_ops_used}/{self.max_action_ops}"
                            sim_res["turns_remaining"] = turns_rem
                            add_tool_message(turn_idx, tc_log, sim_res, img_b64, fn_name)
                            tc_log.update({
                                "status": "ok" if sim_res.get("ok") else "failed_rolled_back",
                                "node_id": node_id,
                                "active_node": tree.active_node,
                                "check_success": raw_chk,
                                "solved": node_rec["solved"],
                                "error": sim_res.get("error"),
                            })
                            turn_rec["tool_calls"].append(tc_log)
                            continue

                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"Unknown tool '{fn_name}'."})
                        tc_log["status"] = "unknown_tool"
                        turn_rec["tool_calls"].append(tc_log)

                    trace_turns.append(turn_rec)
                    tc_brief = ", ".join(
                        f"{c['name']}:{c.get('status')}(n={c.get('node_id', c.get('active_node', '-'))},sol={c.get('solved', False)})"
                        for c in turn_rec["tool_calls"]
                    )
                    print(
                        f"    {self.log_prefix}[Turn {turn_idx}] {latency:.1f}s | tok={usage.get('prompt_tokens',0)}+{usage.get('completion_tokens',0)} | "
                        f"ops={action_ops_used}/{self.max_action_ops} | tree={len(tree.nodes)} solved={tree.solved_nodes} | {tc_brief}",
                        flush=True,
                    )

            # Zero-waste safety net: auto-submit best_solved_node if loop ended without explicit submit
            if submitted_node is None and tree.best_solved() is not None:
                submitted_node = tree.best_solved()
                submission_mode = "auto_fallback"
                termination_reason = "auto_fallback_submit"
                tree.mark_submitted(submitted_node, mode=submission_mode)

            # Pass 2 Clean Recording (with fallback across ranked solved candidates if ever needed)
            pass2_res: Optional[Dict[str, Any]] = None
            pass1_success = bool(init_accepted or (submitted_node is not None and tree.is_solved(submitted_node)))
            traj_path = out_dir / "rescue_traj.pt"
            preview_path = out_dir / "rescue_preview.mp4"

            if submitted_node is not None and submitted_node > 0 and termination_reason != "already_succeeded_at_t_start":
                for cand_id in tree.ranked_solved_nodes(preferred=submitted_node):
                    co = self.sim.checkout_node(cand_id, restore_physics=False)
                    if not co.get("ok"):
                        continue
                    rec = self.sim.record_clean(
                        save_freq=save_freq,
                        save_traj_path=str(traj_path),
                        preview_video_path=str(preview_path),
                        base_video_path=str(episode_dir / "full_video.mp4"),
                        metadata={
                            "episode_name": episode_dir.name,
                            "track": "inplace_recovery",
                            "instruction": instruction,
                            "submitted_node": cand_id,
                            "submission_mode": submission_mode,
                            "submitted_lineage": tree.lineage(cand_id),
                        },
                    )
                    pass2_res = rec
                    if rec.get("hard_gate_passed"):
                        if cand_id != submitted_node:
                            submitted_node = cand_id
                            tree.mark_submitted(cand_id, mode=f"{submission_mode}_pass2_fallback")
                        break
                if pass2_res is None or not pass2_res.get("hard_gate_passed"):
                    termination_reason = "pass2_hard_gate_failed"
        finally:
            conv_archive = {
                "episode_name": episode_dir.name,
                "task_name": task_name,
                "seed": seed,
                "track": "inplace_recovery",
                "t_start": actual_t_start,
                "model": self.model,
                "termination_reason": termination_reason,
                "submitted_node": submitted_node,
                "submission_mode": submission_mode,
                "total_tokens": total_tokens,
                "total_api_sec": round(total_api_sec, 3),
                "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
                "turns": trace_turns,
            }
            (out_dir / "conversation_trace.json").write_text(
                json.dumps(conv_archive, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        result: Dict[str, Any] = {
            "episode_name": episode_dir.name,
            "task_name": task_name,
            "seed": seed,
            "instruction": instruction,
            "track": "inplace_recovery",
            "t_start": actual_t_start,
            "model": self.model,
            "skipped": False,
            "termination_reason": termination_reason,
            "declared_infeasible_reason": declared_infeasible_reason,
            "turns_used": turns_used,
            "exploration_action_ops": action_ops_used,
            "read_queries_used": read_queries_used,
            "truncated_turns": truncated_turns,
            "tree_nodes": len(tree.nodes),
            "checkout_calls": checkout_calls,
            "auto_plan_rollbacks": auto_rollback_count,
            "solved_nodes": list(tree.solved_nodes),
            "best_solved_node": tree.best_solved(),
            "submitted_node": submitted_node,
            "submission_mode": submission_mode,
            "submitted_lineage": tree.lineage(submitted_node) if submitted_node is not None else [],
            "pass1_check_success": pass1_success,
            "pass2_plan_success": bool(pass2_res.get("pass2_plan_success")) if pass2_res else False,
            "pass2_check_success": bool(pass2_res.get("pass2_check_success")) if pass2_res else False,
            "pass2_settled_success": pass2_res.get("pass2_settled_success") if pass2_res else None,
            "pass2_grippers_clear": pass2_res.get("pass2_grippers_clear") if pass2_res else None,
            "pass2_integrity_passed": bool(pass2_res.get("integrity_passed")) if pass2_res else False,
            "pass2_integrity_errors": pass2_res.get("integrity_errors", []) if pass2_res else [],
            "pass2_replay_error": pass2_res.get("replay_error") if pass2_res else None,
            "hard_gate_passed": bool(pass2_res.get("hard_gate_passed")) if pass2_res else False,
            "clean_steps": int(pass2_res.get("clean_steps", 0)) if pass2_res else 0,
            "recorded_frames": int(pass2_res.get("num_frames", 0)) if pass2_res else 0,
            "clean_tool_trace": pass2_res.get("clean_tool_trace", []) if pass2_res else [],
            "trajectory_tree_path": str(tree_path),
            "saved_traj_path": pass2_res.get("saved_traj_path") if pass2_res else None,
            "preview_video_path": pass2_res.get("preview_video_path") if pass2_res else None,
            "total_tokens": total_tokens,
            "total_api_sec": round(total_api_sec, 3),
            "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
        }
        (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def _resolve_episode_dir(rollout_dirs: List[Path], ep_name: str, task_name: str = "") -> Path:
    for base in rollout_dirs:
        for cand in (base / ep_name, base / task_name / ep_name if task_name else None):
            if cand is not None and (cand / "replay_trace.pt").is_file():
                return cand
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / ep_name / "replay_trace.pt").is_file():
                    return child / ep_name
    raise FileNotFoundError(f"Episode '{ep_name}' not found under {[str(p) for p in rollout_dirs]}")


def _resolve_worker_urls(
    sim_url: str,
    sim_urls: Optional[List[str]] = None,
    workers_json_path: Optional[Path] = None,
) -> List[str]:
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

    healthy: List[str] = []
    for u in urls:
        try:
            h = SimServerClient(base_url=u).health()
            if h.get("status") == "ok":
                healthy.append(u)
                pkg = h.get("rua_pkg")
                if pkg and pkg != "etude.rua_repair.inplace_recovery":
                    print(f"[RUABatch] WARNING: Worker {u} loaded rua_pkg={pkg}, expected etude.rua_repair.inplace_recovery", flush=True)
                print(f"[RUABatch] Worker READY: {u} | gpu={h.get('gpu_name')} | vram={h.get('vram_alloc_gb')}GB | pkg={pkg}", flush=True)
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
    resume: bool = False,
) -> Dict[str, Any]:
    """Run concurrent Track 2 in-place recovery at `t_now` with `--resume` and atomic summary flushing."""
    t_batch0 = time.perf_counter()
    rollout_dirs = [Path(p).resolve() for p in (rollout_dir if isinstance(rollout_dir, (list, tuple)) else [rollout_dir])]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    insp = json.loads(Path(inspector_summary_path).read_text(encoding="utf-8"))
    ep_records = insp["episodes"]
    if episodes is not None:
        ep_set = set(episodes)
        ep_records = [e for e in ep_records if e["episode_name"] in ep_set]

    def _load_resumable(ep_name: str) -> Optional[Dict[str, Any]]:
        if not resume:
            return None
        res_path = output_dir / ep_name / "inplace_recovery" / "result.json"
        if not res_path.is_file():
            return None
        try:
            rec = json.loads(res_path.read_text(encoding="utf-8"))
            if rec.get("termination_reason") == "execution_error":
                return None
            return rec
        except Exception:
            return None

    summary_entries: List[Dict[str, Any]] = []
    runnable_jobs: List[Tuple[int, str, Dict[str, Any]]] = []
    resumed_count = 0
    for ep_rec in ep_records:
        prev = _load_resumable(ep_rec["episode_name"])
        if prev is not None:
            resumed_count += 1
            summary_entries.append(prev)
        else:
            runnable_jobs.append((0, "inplace_recovery", ep_rec))

    if resume:
        print(f"[RUABatch] Resume enabled: skipped {resumed_count} completed episode(s), {len(runnable_jobs)} remaining.", flush=True)

    worker_urls = _resolve_worker_urls(sim_url, sim_urls, workers_json_path) if runnable_jobs else []
    num_workers = len(worker_urls)
    api_keys = load_rua_api_keys(api_keys_path) if api_keys_path is not None else ()
    if api_keys:
        print(f"[RUABatch] Loaded {len(api_keys)} rotated API keys from {api_keys_path}", flush=True)

    pending = RUAJobQueue(runnable_jobs, api_keys, output_dir / "api_dispatch.jsonl")
    worker_queue: queue.Queue[str] = queue.Queue()
    for u in worker_urls:
        worker_queue.put(u)
    summary_lock = threading.Lock()
    sum_path = output_dir / "rua_summary.json"
    existing_by_ep: Dict[str, Dict[str, Any]] = {}
    if sum_path.exists():
        try:
            for r in json.loads(sum_path.read_text(encoding="utf-8")).get("results", []):
                existing_by_ep[r["episode_name"]] = r
        except Exception:
            pass
    for r in summary_entries:
        existing_by_ep[r["episode_name"]] = r

    def _flush_summary() -> Dict[str, Any]:
        batch_wall_sec = round(time.perf_counter() - t_batch0, 2)
        merged = sorted(existing_by_ep.values(), key=lambda x: x["episode_name"])
        sum_wall = round(sum(float(r.get("total_wall_sec", 0.0) or 0.0) for r in merged), 2)
        summary_out = {
            "rua_pkg": "etude.rua_repair.inplace_recovery",
            "model": model,
            "worker_urls": worker_urls,
            "num_workers": num_workers,
            "save_freq": save_freq,
            "max_action_ops": max_action_ops,
            "max_total_turns": max_total_turns,
            "batch_wall_sec": batch_wall_sec,
            "sum_individual_wall_sec": sum_wall,
            "concurrency_speedup": round(sum_wall / max(batch_wall_sec, 0.01), 2),
            "track2_total": len(merged),
            "track2_skipped": sum(1 for r in merged if r.get("skipped")),
            "track2_attempted": sum(1 for r in merged if not r.get("skipped")),
            "track2_passed": sum(1 for r in merged if r.get("hard_gate_passed")),
            "explicit_submits": sum(1 for r in merged if r.get("submission_mode") == "explicit_submit"),
            "auto_fallbacks": sum(1 for r in merged if r.get("submission_mode") == "auto_fallback"),
            "results": merged,
        }
        tmp = sum_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(sum_path)
        return summary_out

    def _execute_job(ep_rec: Dict[str, Any], api_key: Optional[RUAApiKey]) -> Dict[str, Any]:
        ep_name = ep_rec["episode_name"]
        ep_dir = _resolve_episode_dir(rollout_dirs, ep_name, str(ep_rec.get("task_name") or ""))
        raw_t_now = ep_rec.get("t_now")
        t_now = int(raw_t_now) if (raw_t_now is not None and not isinstance(raw_t_now, bool)) else None

        w_url = worker_queue.get()
        w_port = w_url.rsplit(":", 1)[-1]
        prefix = f"[W:{w_port}|{ep_name.split('_seed')[0]}:T2] "
        try:
            out_t2 = output_dir / ep_name / "inplace_recovery"
            out_t2.mkdir(parents=True, exist_ok=True)
            diagnostics = RUAApiDiagnostics(out_t2 / "api_errors.jsonl", api_key) if api_key is not None else None
            agent = InplaceRecoveryAgent(
                api_config_path=api_config_path,
                sim_url=w_url,
                model_override=model,
                max_tokens=max_tokens,
                max_action_ops=max_action_ops,
                max_total_turns=max_total_turns,
                log_prefix=prefix,
                api_diagnostics=diagnostics,
            )
            print(f"{prefix}START t_now={t_now}", flush=True)
            res = agent.recover_episode(episode_dir=ep_dir, out_dir=out_t2, t_now=t_now, save_freq=save_freq)
            res["worker_url"] = w_url
            if api_key is not None:
                res["api_key_alias"] = api_key.alias
            (out_t2 / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"{prefix}DONE | t_now={res['t_start']} | turns={res['turns_used']} ops={res['exploration_action_ops']} "
                f"tree={res['tree_nodes']} co={res['checkout_calls']} solved={res['solved_nodes']} mode={res['submission_mode']} | "
                f"P1={res['pass1_check_success']} P2={res['pass2_check_success']} GATE={res['hard_gate_passed']} | "
                f"clean={res['clean_steps']} frames={res['recorded_frames']} | wall={res['total_wall_sec']}s",
                flush=True,
            )
            return res
        finally:
            worker_queue.put(w_url)

    def _run_next() -> Dict[str, Any]:
        job, api_key = pending.take()
        _, _, ep_rec = job
        try:
            return _execute_job(ep_rec, api_key)
        except Exception as exc:
            ep_name = ep_rec["episode_name"]
            res = {
                "episode_name": ep_name,
                "task_name": ep_rec.get("task_name"),
                "seed": ep_rec.get("seed"),
                "track": "inplace_recovery",
                "model": model,
                "termination_reason": "execution_error",
                "error": f"{type(exc).__name__}: {exc}",
                "hard_gate_passed": False,
                "clean_steps": 0,
                "recorded_frames": 0,
            }
            p = output_dir / ep_name / "inplace_recovery" / "result.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[RUABatch] {ep_name} execution error: {exc}", flush=True)
            return res

    completed_now = 0
    if runnable_jobs:
        print(f"[RUABatch] Dispatching {len(runnable_jobs)} job(s) across {num_workers} worker(s)...", flush=True)
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(_run_next) for _ in runnable_jobs]
            for fut in as_completed(futures):
                res = fut.result()
                with summary_lock:
                    completed_now += 1
                    existing_by_ep[res["episode_name"]] = res
                    snap = _flush_summary()
                print(
                    f"[RUABatch PROGRESS] run={completed_now}/{len(runnable_jobs)} (resumed={resumed_count}) | "
                    f"Track2={snap['track2_passed']}/{snap['track2_attempted']} (skip={snap['track2_skipped']}) | wall={snap['batch_wall_sec']}s",
                    flush=True,
                )

    summary_out = _flush_summary()
    print(
        f"\n[RUABatch DONE] Track2={summary_out['track2_passed']}/{summary_out['track2_attempted']} "
        f"(skipped={summary_out['track2_skipped']}, explicit={summary_out['explicit_submits']}, fallback={summary_out['auto_fallbacks']}) | "
        f"batch_wall={summary_out['batch_wall_sec']}s | summary={sum_path}",
        flush=True,
    )
    return summary_out


def main() -> None:
    parser = argparse.ArgumentParser(description="In-Place Recovery RUA Runner (Trajectory Tree + Two-Phase Refinement)")
    parser.add_argument("--rollout-dir", nargs="+", required=True)
    parser.add_argument("--inspector-summary", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--sim-url", type=str, default="http://127.0.0.1:18102")
    parser.add_argument("--sim-urls", nargs="+", default=None)
    parser.add_argument("--workers-json", type=str, default=str(ETUDE_ROOT / "outputs/sim_workers.json"))
    parser.add_argument("--api-config", type=str, default=str(ETUDE_ROOT / "configs/api.yaml"))
    parser.add_argument("--api-keys", type=Path, default=None)
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-action-ops", type=int, default=30)
    parser.add_argument("--max-total-turns", type=int, default=60)
    parser.add_argument("--save-freq", type=int, default=15)
    parser.add_argument("--episodes", nargs="+", default=None)
    parser.add_argument("--resume", action="store_true", default=False)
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
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
