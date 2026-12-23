"""CPU-side VLM recovery agent for the resident simulator workers.

Call simulator tools over HTTP and request an independent Pass 2 recording of
the selected path. Archive model exchanges and simulator observations.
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

from etude.serving.vlm_http import ModelGatewayError, ModelGatewayThrottled, check_model_response, check_model_stream_error
from .agent_tools import RUA_SYSTEM_PROMPT, RUA_TOOL_SCHEMAS, RUA_TREE_PROMPT, RUA_VIDEO_PROMPT, trajectory_tools

ETUDE_ROOT = Path(__file__).resolve().parents[3]
MAX_RATE_LIMIT_RETRIES = 5
RATE_LIMIT_BACKOFF_CAP_SEC = 300.0
_CAUSAL_INITIAL_LEAD = 6
_CAUSAL_RETRY_LEAD = 16

_ACTION_TOOLS = frozenset(
    {
        "grasp_object",
        "place_object",
        "move_by_displacement",
        "move_to_pose",
        "set_gripper",
        "back_to_origin",
        "rollback",
    }
)
_TREE_READS = {"get_trajectory_tree": "inspect", "replay_motion": "replay", "replay_motion_video": "replay"}
_READ_TOOLS = frozenset({"get_scene_state", "get_object_details", "compute_geometry", *_TREE_READS})


def _save_result(path: Path, result: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _compact_tool_result(result: Dict[str, Any], discarded: bool) -> Dict[str, Any]:
    keys = (
        "ok", "error", "rolled_back", "rolled_back_to", "dropped_steps", "step_idx",
        "stack_depth", "check_success", "planning_failure", "object_id", "model_name",
        "arm", "reachable", "pre_placement_status", "final_placement_status", "num_feasible",
        "pre_grasp_feasible", "requires_held_object", "grasp_contact",
        "unchanged_since_turn", "observation_status",
        "duplicate_failed_grasp", "untried_grasp_ids",
        "table_handoff_candidates", "alternatives_observed", "num_estimated_placement_reachable", "arm_diagnostics",
        "node_id", "active_node", "active_lineage", "successful_candidates",
    )
    compact = {key: result[key] for key in keys if key in result}
    effects = [row for row in result.get("motion_phases", []) if row["phase"].startswith("Try ")]
    if effects:
        compact["last_executed_effect"] = effects[-1]
    if discarded:
        compact["observation"] = "Discarded by rollback. The tool call is historical."
        return compact
    state = result.get("scene_state")
    if state:
        compact["scene_state"] = {
            "check_success": state["check_success"],
            "object_positions": {
                oid: obj["pose_xyz_wxyz"][:3] for oid, obj in state["objects"].items()
            },
            "active_contacts": state["active_contacts"],
        }
        if state.get("pending_release"):
            compact["scene_state"]["pending_release"] = state["pending_release"]
    if result.get("candidates"):
        compact["candidates"] = [
            {key: candidate[key] for key in (
                "grasp_candidate_id", "arm", "grasp_type", "tcp_xyz", "failed_pickup_here",
                "estimated_placement_reachable", "surface_opening_m",
            ) if key in candidate}
            for candidate in result["candidates"] if "grasp_candidate_id" in candidate
        ]
    if not compact:
        compact["observation"] = "Earlier geometry result. Query again if needed."
    return compact


def _request_messages(
    messages: List[Dict[str, Any]], observations: Dict[int, Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Preserve original observations and omit repeated read-only exchanges."""
    cached_reads = {
        entry["log"]["id"]: entry for entry in observations.values()
        if entry["log"].get("status") == "cached"
    }
    live = [
        entry for entry in observations.values()
        if not entry["discarded"] and entry["log"]["id"] not in cached_reads
    ]
    recent_turns = set(sorted({entry["turn"] for entry in live})[-2:])
    state_turns = set(sorted({entry["turn"] for entry in live if entry["image"] and "scene_state" in entry["result"]})[-2:])
    request = list(messages)
    last_assistant = max((index for index, item in enumerate(messages) if item["role"] == "assistant"), default=-1)
    for index, item in enumerate(messages[:last_assistant]):
        if item["role"] == "assistant" and item.get("tool_calls") and item.get("content"):
            request[index] = {**item, "content": None}
    image_results = [
        index for index, entry in observations.items()
        if entry["image"] and not entry["discarded"] and entry["log"]["id"] not in cached_reads
    ]
    last_scene = next(
        (index for index in reversed(image_results) if "scene_state" in observations[index]["result"]), None,
    )
    recent_images = {last_scene} if last_scene is not None else set()
    for index in reversed(image_results):
        if len(recent_images) == 2:
            break
        recent_images.add(index)
    compacted = 0
    for index, entry in observations.items():
        if entry["log"]["id"] in cached_reads:
            continue
        discarded = entry["discarded"]
        has_scene = "scene_state" in entry["result"]
        keep = entry["turn"] in (state_turns if has_scene else recent_turns)
        if discarded or not keep:
            content = json.dumps(_compact_tool_result(entry["result"], discarded), ensure_ascii=False)
            request[index] = {**request[index], "content": content}
            compacted += 1
        elif entry["image"] and index not in recent_images:
            request[index] = {
                **request[index],
                "content": [item for item in request[index]["content"] if item["type"] == "text"],
            }

    # Remove the assistant call and its matching tool response together. Keep
    # other calls from the same turn and leave the on-disk trace untouched.
    history = []
    for message in request:
        if message["role"] == "tool" and message["tool_call_id"] in cached_reads:
            continue
        calls = message.get("tool_calls")
        if calls:
            unique_calls = [call for call in calls if call["id"] not in cached_reads]
            if not unique_calls:
                continue
            if len(unique_calls) != len(calls):
                message = {**message, "tool_calls": unique_calls}
        history.append(message)
    if last_assistant >= 0:
        last_calls = messages[last_assistant].get("tool_calls") or []
        if last_calls and all(call["id"] in cached_reads for call in last_calls):
            summary = [
                {
                    "tool": entry["log"]["name"], "args": entry["log"]["args"],
                    "answered_at_turn": entry["result"]["unchanged_since_turn"],
                    **{
                        key: entry["result"][key]
                        for key in ("reachable", "pre_placement_status", "final_placement_status", "error")
                        if key in entry["result"]
                    },
                }
                for entry in (cached_reads[call["id"]] for call in last_calls)
            ]
            history.append({
                "role": "user",
                "content": (
                    "These reads repeated queries that already had answers at the same checkpoint. "
                    "Use that evidence to choose a different next step. If a placement approach is "
                    "unreachable, consider a different approach, grasp, or handoff. You may use any "
                    "observation or action tool that helps. " + json.dumps(summary, ensure_ascii=False)
                ),
            })
    image_count = sum(
        item.get("type") == "image_url"
        for msg in history if isinstance(msg.get("content"), list)
        for item in msg["content"]
    )
    video_count = sum(
        item.get("type") == "video_url"
        for msg in history if isinstance(msg.get("content"), list)
        for item in msg["content"]
    )
    return history, {
        "images": image_count, "videos": video_count, "compacted_tool_results": compacted,
        "omitted_cached_reads": len(cached_reads),
    }


class SimServerClient:
    """Thin HTTP client for `src/etude/serving/sim_server.py`."""

    def __init__(self, base_url: str = "http://127.0.0.1:18102", timeout: float = 180.0) -> None:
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
        **options: Any,
    ) -> Dict[str, Any]:
        return self._post(
            "/reset_episode",
            {
                "task_name": task_name,
                "seed": int(seed),
                "executed_actions": executed_actions,
                "t_start": int(t_start),
                **options,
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

    def exec_tool(self, tool_name: str, args: Dict[str, Any], reference_node: Optional[int] = None) -> Dict[str, Any]:
        return self._post("/exec_tool", {"tool_name": tool_name, "args": args, "reference_node": reference_node})

    def trajectory(self, op: str, **args: Any) -> Dict[str, Any]:
        return self._post("/trajectory", {**args, "op": op})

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


class ModelCooldown:
    """Share a gateway cooldown without serializing ordinary requests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._not_before = 0.0

    def defer(self, delay_s: float) -> None:
        with self._lock:
            self._not_before = max(self._not_before, time.monotonic() + delay_s)

    def wait(self) -> None:
        while True:
            with self._lock:
                remaining = self._not_before - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(remaining)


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
        disable_thinking: bool = False,
        use_tree: bool = False,
        video_feedback: bool = False,
        refine_actions: int = 8,
        refine_turns: int = 12,
        model_cooldown: Optional[ModelCooldown] = None,
    ) -> None:
        if int(max_tokens) < 8192:
            raise ValueError(f"max_tokens must be >= 8192, got {max_tokens}")
        with open(api_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        prov_name = cfg.get("default_provider") or next(iter(cfg["providers"].keys()))
        prov = cfg["providers"][prov_name]
        self.base_url = str(prov["base_url"]).rstrip("/")
        self.api_key = str(prov["api_key"])
        self.model = str(model_override or prov["model"])
        self.max_tokens = int(max_tokens)
        self.max_action_ops = int(max_action_ops)
        self.max_total_turns = int(max_total_turns)
        self.temperature = float(temperature)
        self.max_retries = int(max_retries)
        self.log_prefix = str(log_prefix)
        self.disable_thinking = disable_thinking
        self.use_tree = use_tree
        self.video_feedback = video_feedback
        self.refine_actions = refine_actions
        self.refine_turns = refine_turns
        self.model_cooldown = model_cooldown if model_cooldown is not None else ModelCooldown()
        self.schemas = RUA_TOOL_SCHEMAS + (trajectory_tools(video_feedback) if use_tree else [])
        self.sim = SimServerClient(base_url=sim_url)

    def _call_chat_stream(self, messages: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], float]:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": self.schemas,
            "tool_choice": "auto",
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.disable_thinking:
            payload["thinking"] = {"type": "disabled"}
        endpoint = self.base_url + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err: Optional[Exception] = None
        transient_failures = 0
        throttle_retries = 0
        next_rate_delay = 2.0
        while transient_failures < self.max_retries:
            self.model_cooldown.wait()
            t0 = time.perf_counter()
            try:
                with requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=(20, 240),
                    stream=True,
                ) as resp:
                    retry_after = resp.headers.get("Retry-After", "")
                    check_model_response(resp)

                    resp.encoding = "utf-8"
                    reasoning_parts: List[str] = []
                    content_parts: List[str] = []
                    tc_by_idx: Dict[int, Dict[str, Any]] = {}
                    finish_reason: Optional[str] = None
                    usage: Dict[str, Any] = {}

                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if chunk.get("error"):
                            check_model_stream_error(chunk["error"], retry_after)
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

                if finish_reason is None:
                    raise RuntimeError("The model stream ended before its final choice.")
                latency = time.perf_counter() - t0
                tool_calls = [tc_by_idx[i] for i in sorted(tc_by_idx.keys())]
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
            except ModelGatewayThrottled as exc:
                if throttle_retries >= MAX_RATE_LIMIT_RETRIES:
                    self.model_cooldown.defer(exc.retry_after_s)
                    raise
                throttle_retries += 1
                delay = max(next_rate_delay, exc.retry_after_s)
                next_rate_delay = min(RATE_LIMIT_BACKOFF_CAP_SEC, 2.0 * delay)
                wait = delay + random.uniform(0.2, 1.5)
                self.model_cooldown.defer(wait)
                print(
                    f"  {self.log_prefix}[RUA rate-limit retry {throttle_retries}/{MAX_RATE_LIMIT_RETRIES}] "
                    f"model={self.model} shared_cooldown={wait:.1f}s",
                    flush=True,
                )
                continue
            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else None
                if code is not None and 400 <= code < 500 and code != 408:
                    raise ModelGatewayError(code) from None
                last_err = ModelGatewayError(code) if code is not None else exc
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                last_err = exc
            transient_failures += 1
            if transient_failures < self.max_retries:
                wait = min(30.0, 2.0 * (2 ** (transient_failures - 1))) + random.uniform(0.2, 1.5)
                print(f"  {self.log_prefix}[RUA API retry {transient_failures}] model={self.model} error={type(last_err).__name__}", flush=True)
                time.sleep(wait)
        if isinstance(last_err, ModelGatewayError):
            raise last_err from None
        if isinstance(last_err, requests.RequestException):
            raise ModelGatewayError(0, type(last_err).__name__) from None
        raise RuntimeError(f"RUA VLM API failed after {self.max_retries} attempts ({type(last_err).__name__}).")

    def rescue_single_attempt(
        self,
        episode_dir: Path,
        out_dir: Path,
        track: str,
        t_start: int,
        inspector_diagnosis: Dict[str, Any],
        save_freq: int = 15,
    ) -> Dict[str, Any]:
        """Execute one full Pass 1 (exploration) + Pass 2 (clean recording) rescue attempt."""
        episode_dir = Path(episode_dir).resolve()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        trace = torch.load(episode_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
        task_name = str(trace["task_name"])
        seed = int(trace["seed"])
        instruction = str(trace["instruction"])
        executed_actions = [list(map(float, row)) for row in trace["executed_actions"]]

        t_wall0 = time.perf_counter()
        reset_res = self.sim.reset_episode(
            task_name=task_name,
            seed=seed,
            executed_actions=executed_actions,
            t_start=int(t_start),
            trajectory_tree_path=str(out_dir / "trajectory_tree.json") if self.use_tree else None,
            source_rollout=str(episode_dir / "replay_trace.pt"),
            video_feedback=self.video_feedback,
        )
        init_img_b64 = reset_res.pop("head_rgb_b64", None)
        init_state = reset_res["scene_state"]

        # Context hints from Step 2A-v2 Inspector (purely advisory, task-agnostic)
        cp = inspector_diagnosis.get("causal_path") or {}
        rp = inspector_diagnosis.get("recovery_path") or {}
        if track == "causal_prevention":
            advisory = (
                f"Track: `causal_prevention` (taking over at step={t_start}, just before causal failure point t_cause={cp.get('t_cause')}).\n"
                f"Upstream diagnosis mechanism: `{cp.get('failure_mechanism')}`.\n"
                f"Upstream evidence: {cp.get('evidence_summary', '')}\n"
                f"Advisory direction: {cp.get('counterfactual_think', '')}"
            )
        else:
            advisory = (
                f"Track: `inplace_recovery` (taking over at alarm step t_now={t_start}; feasibility={rp.get('recovery_feasibility')}).\n"
                f"Upstream rationale: {rp.get('recovery_rationale', '')}\n"
                f"Advisory direction: {rp.get('recovery_think', '')}"
            )

        turn0_text = (
            f"## Rescue Task Setup\n"
            f"- Task: `{task_name}` (seed={seed})\n"
            f"- Instruction: \"{instruction}\"\n"
            f"- {advisory}\n"
            f"- Action/Rollback budget: **{self.max_action_ops}** operations (`get_scene_state`, `get_object_details`, `compute_geometry` are read-only and free).\n"
            f"- Current checkpoint stack depth: `0` (checkpoint `0` = initial takeover state `S_0`).\n\n"
            f"## Initial Privileged Scene State\n"
            f"```json\n{json.dumps(init_state, indent=2)}\n```\n\n"
            f"Find the first working recovery. Use the relevant contact or functional points, try a motion, and use the actual outcome to choose the next action."
        )

        turn0_blocks: List[Dict[str, Any]] = []
        if init_img_b64:
            turn0_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{init_img_b64}"}})
        turn0_blocks.append({"type": "text", "text": turn0_text})

        prompt = RUA_SYSTEM_PROMPT
        if self.use_tree:
            prompt += RUA_TREE_PROMPT
        if self.video_feedback:
            prompt += RUA_VIDEO_PROMPT
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": turn0_blocks},
        ]
        observations: Dict[int, Dict[str, Any]] = {}
        read_results: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        checkpoints = [0]
        failed_actions: Dict[tuple, Dict[str, Any]] = {}
        current_depth = 0

        def archive_media(filename: str, encoded: Optional[str]) -> Optional[str]:
            if not encoded:
                return None
            image_dir = out_dir / "observations"
            image_dir.mkdir(exist_ok=True)
            path = image_dir / filename
            path.write_bytes(base64.b64decode(encoded))
            return str(path.relative_to(out_dir))

        def add_observation(
            turn: int, log: Dict[str, Any], result: Dict[str, Any], image: Optional[str]
        ) -> None:
            nonlocal current_depth
            visual_feedback = result.pop("visual_feedback_b64", None)
            motion_clip = result.pop("motion_clip_b64", None)
            motion_video = result.pop("motion_video_b64", None)
            media_prefix = f"turn{turn:02d}_tool{len(observations) + 1:03d}"
            if visual_feedback:
                if image and not self.use_tree:
                    log["head_image"] = archive_media(f"{media_prefix}_head.jpg", image)
                image = visual_feedback
                if "scene_state" in result or "replayed_node" in result:
                    result["visual_feedback"] = "Panels are chronological. For each movement, top is the endpoint, lower left is a mid-move frame, and lower right is the working wrist when available."
                else:
                    result["visual_feedback"] = "Yellow marks the target, cyan is the approach and magenta is the jaw axis."
            if motion_clip:
                log["motion_clip"] = archive_media(f"{media_prefix}_motion.webp", motion_clip)
            if motion_video:
                result["video_feedback"] = "A silent ordered MP4 is attached."
                if not self.use_tree:
                    log["motion_video"] = archive_media(f"{media_prefix}_motion.mp4", motion_video)
            new_depth = result.get("stack_depth", current_depth)
            if result.get("ok") and ("rolled_back_to" in result or result.get("switched_branch")):
                active_lineage = result.get("active_lineage")
                for entry in observations.values():
                    active = entry["node"] in active_lineage if active_lineage is not None else entry["depth"] <= new_depth
                    if not active and not entry["discarded"]:
                        entry["discarded"] = True
                        entry["log"]["discarded_by_rollback_at_turn"] = turn
            current_depth = new_depth
            observations[len(messages)] = {
                "turn": turn, "depth": current_depth, "discarded": False, "result": result,
                "image": bool(image or motion_video), "log": log, "node": result.get("active_node"),
            }
            content: Any = json.dumps(result, ensure_ascii=False)
            if image or motion_video:
                content = [{"type": "text", "text": content}]
                if image:
                    content.insert(0, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}})
                if motion_video:
                    content.insert(0, {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{motion_video}"}})
            messages.append({"role": "tool", "tool_call_id": log["id"], "content": content})
            log["result"] = result
            log["image"] = archive_media(f"{media_prefix}.jpg", image)

        trace_turns: List[Dict[str, Any]] = [
            {
                "turn": 0,
                "role": "user_takeover_init",
                "t_start": int(t_start),
                "reset_timings": {
                    "setup_sec": reset_res.get("setup_sec"),
                    "replay_sec": reset_res.get("replay_sec"),
                    "s0_capture_ms": reset_res.get("s0_capture_ms"),
                },
                "text": turn0_text,
                "image": archive_media("turn00_takeover.jpg", init_img_b64),
            }
        ]

        action_ops_used = 0
        rollback_count = 0
        auto_rollback_count = 0
        read_queries_used = 0
        consecutive_length_trunc = 0
        truncated_turns = 0
        pass1_success = bool(init_state.get("check_success", False))
        declared_infeasible_reason: Optional[str] = None
        termination_reason = "budget_exhausted"
        total_tokens = {"prompt": 0, "completion": 0, "total": 0}
        total_api_sec = 0.0
        action_limit = self.max_action_ops
        turn_limit = self.max_total_turns
        candidates: Dict[int, tuple] = {}
        submitted_node: Optional[int] = None
        final_node: Optional[int] = None

        if pass1_success:
            termination_reason = "already_succeeded_at_t_start"

        def perform_action(name: str, args: Dict[str, Any], reference_node: Optional[int] = None) -> Dict[str, Any]:
            nonlocal action_ops_used, rollback_count, auto_rollback_count
            action_ops_used += 1
            if name == "rollback":
                rollback_count += 1
                result = self.sim.rollback(int(args.get("to_step", 0)))
                if result.get("ok"):
                    del checkpoints[int(result["rolled_back_to"]) + 1:]
                return result

            action_key = (checkpoints[-1], name, json.dumps(args, sort_keys=True))
            previous_failure = failed_actions.get(action_key)
            if previous_failure is not None:
                return {
                    **previous_failure, "ok": False, "stack_depth": current_depth,
                    "error": f"The same action already failed at this checkpoint. {previous_failure['error']}",
                }
            result = self.sim.exec_tool(name, args, reference_node=reference_node)
            if result.get("ok"):
                checkpoints.append(action_ops_used)
            elif result.get("rolled_back"):
                auto_rollback_count += 1
                if not self.use_tree:
                    failed_actions[action_key] = {
                        "error": result.get("error", "Motion failed."),
                        "planning_failure": result.get("planning_failure"),
                    }
            return result

        def checkout(node: int) -> Dict[str, Any]:
            nonlocal action_ops_used
            action_ops_used += 1
            result = self.sim.trajectory("checkout", node_id=node)
            if result.get("ok"):
                checkpoints[:] = result["active_lineage"]
                read_results.clear()
            return result

        def edit(args: Dict[str, Any], log: Dict[str, Any]) -> Dict[str, Any]:
            anchor, leaf = int(args["anchor"]), int(args["leaf"])
            suffix = self.sim.trajectory("suffix", anchor=anchor, leaf=leaf, delete=int(args["delete"]))
            if suffix.get("error"):
                return suffix
            additions = args.get("actions", [])
            if not isinstance(additions, list) or any(
                not isinstance(row, dict) or row.get("tool_name") not in _ACTION_TOOLS - {"rollback"}
                or not isinstance(row.get("args"), dict) for row in additions
            ):
                return {"ok": False, "error": "Edits accept native motion tools with object arguments."}
            sequence = additions + suffix["actions"]
            if 1 + len(sequence) > action_limit - action_ops_used:
                return {"ok": False, "error": "The checkout and edited suffix exceed the remaining motion budget."}
            result = checkout(anchor)
            log["edited_motions"] = []
            log["edit_goals"] = []
            changed_branch = result.get("ok")
            for row in sequence:
                if not result.get("ok"):
                    break
                result = perform_action(row["tool_name"], row["args"], row.get("reference_node"))
                log["edited_motions"].append({
                    "node_id": result.get("node_id"), "ok": result.get("ok"), "error": result.get("error"),
                })
                if result.get("check_success"):
                    log["edit_goals"].append((result["active_node"], result["stack_depth"], result["trajectory_ticks"]))
            if changed_branch:
                result["switched_branch"] = True
            return result

        def try_alternatives(turn: int, log: Dict[str, Any], args: Dict[str, Any]) -> Dict[str, Any]:
            name, options = args.get("tool_name"), args.get("alternatives")
            if name not in ("grasp_object", "place_object") or not isinstance(options, list) or not options:
                return {"ok": False, "error": "Provide grasp_object or place_object and a nonempty alternatives list."}
            if any(
                not isinstance(option, dict) or not option.get("object_id") or option.get("arm") not in ("left", "right")
                for option in options
            ):
                return {"ok": False, "error": "Each alternative needs the selected object and arm."}
            if len({option["object_id"] for option in options}) != 1:
                return {"ok": False, "error": "All alternatives must act on the same object."}

            attempts = []
            log["alternative_attempts"] = attempts
            result: Dict[str, Any] = {}
            for index, option in enumerate(options, start=1):
                if action_ops_used >= action_limit:
                    break
                result = perform_action(name, option)
                prefix = f"turn{turn:02d}_tool{len(observations) + 1:03d}_alternative{index:02d}"
                motion_clip = archive_media(f"{prefix}_motion.webp", result.pop("motion_clip_b64", None))
                panel = result.get("visual_feedback_b64") or result.get("head_rgb_b64")
                attempts.append({
                    "args": option, "result": {k: v for k, v in result.items() if not k.endswith("_b64")},
                    "motion_clip": motion_clip, "image": archive_media(f"{prefix}.jpg", panel),
                })
                if result.get("ok"):
                    break
            result["alternatives_observed"] = [
                {
                    "index": index, "ok": attempt["result"].get("ok", False),
                    "planning_failure": attempt["result"].get("planning_failure"),
                    "error": attempt["result"].get("error"),
                }
                for index, attempt in enumerate(attempts, start=1)
            ]
            if result.get("ok") or name == "grasp_object":
                read_results.clear()
            return result

        for turn_idx in range(1, self.max_total_turns + self.refine_turns * self.use_tree + 1):
            if (pass1_success and not self.use_tree) or declared_infeasible_reason is not None or submitted_node is not None:
                break
            if turn_idx > turn_limit or action_ops_used >= action_limit:
                termination_reason = "action_budget_exhausted"
                break

            request, context_metrics = _request_messages(messages, observations)
            if candidates:
                request.append({"role": "user", "content": f"Refinement. Successful candidate nodes: {list(candidates)}. Remaining motion budget: {action_limit - action_ops_used}. Submit the preferred candidate when ready."})
            resp, latency = self._call_chat_stream(request)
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
                "request_context": context_metrics,
                "tool_choice": "auto",
                "reasoning_content": resp.get("reasoning_content"),
                "content": resp.get("content"),
                "tool_calls": [],
            }

            if not tool_calls or fin_reason == "length":
                if fin_reason == "length":
                    truncated_turns += 1
                    consecutive_length_trunc += 1
                    print(
                        f"    {self.log_prefix}[Turn {turn_idx}] TRUNCATED (length, {latency:.1f}s, comp_tok={usage.get('completion_tokens')}) "
                        f"consec={consecutive_length_trunc}/3",
                        flush=True,
                    )
                    nudge = (
                        "Your previous response hit the token limit before emitting a tool call. "
                        "Keep your reasoning brief (2–3 sentences) and immediately invoke the single most "
                        "appropriate tool for the current scene state, or call `declare_infeasible` if recovery is impossible."
                    )
                    assistant_placeholder = "[Previous response was cut off before a complete tool turn.]"
                    turn_rec["unexecuted_tool_calls"] = tool_calls
                    messages.append({"role": "assistant", "content": assistant_placeholder})
                    messages.append({"role": "user", "content": nudge})
                    turn_rec["nudge"] = nudge
                    trace_turns.append(turn_rec)
                    if consecutive_length_trunc >= 3:
                        termination_reason = "repeated_reasoning_truncation"
                        break
                    continue

                consecutive_length_trunc = 0
                messages.append({"role": "assistant", "content": resp.get("content") or ""})
                nudge = (
                    f"Please call one of the available tools (Remaining action/rollback budget: "
                    f"{self.max_action_ops - action_ops_used}/{self.max_action_ops}), or call `declare_infeasible` if rescue is impossible."
                )
                print(f"    [Turn {turn_idx}] NO_TOOL ({latency:.1f}s, fin={fin_reason}) -> nudging", flush=True)
                messages.append({"role": "user", "content": nudge})
                turn_rec["nudge"] = nudge
                trace_turns.append(turn_rec)
                continue

            consecutive_length_trunc = 0
            for index, tc in enumerate(tool_calls):
                if not tc.get("id"):
                    tc["id"] = f"call_{turn_idx}_{index}"
            assistant_msg: Dict[str, Any] = {"role": "assistant", "content": resp.get("content"), "tool_calls": tool_calls}
            if not self.disable_thinking and resp.get("reasoning_content"):
                assistant_msg["reasoning_content"] = resp["reasoning_content"]
            messages.append(assistant_msg)

            for tc in tool_calls:
                tc_id = tc.get("id") or f"call_{turn_idx}"
                fn_name = (tc.get("function") or {}).get("name", "")
                raw_args = (tc.get("function") or {}).get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if raw_args else {}
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Expected a JSON object")
                except Exception as exc:
                    parsed_args = {"_parse_error": str(exc), "_raw": raw_args}

                tc_log: Dict[str, Any] = {"id": tc_id, "name": fn_name, "args": parsed_args}

                if "_parse_error" in parsed_args:
                    msg = f"Invalid JSON arguments for {fn_name}: {parsed_args['_parse_error']}"
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                    tc_log["status"] = "parse_error"
                    turn_rec["tool_calls"].append(tc_log)
                    continue

                if submitted_node is not None:
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": "A trajectory was already submitted."})
                    continue

                if self.use_tree and fn_name == "submit_trajectory":
                    target = parsed_args.get("node_id")
                    if isinstance(target, int) and target in candidates:
                        submitted_node = target
                        termination_reason = "trajectory_submitted"
                        status = "submitted"
                    else:
                        status = "Select a node that has already reached the task goal."
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": status})
                    tc_log["status"] = status
                    turn_rec["tool_calls"].append(tc_log)
                    continue

                if fn_name == "declare_infeasible":
                    if candidates:
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": "A successful candidate exists. Submit it if refinement is complete."})
                        continue
                    declared_infeasible_reason = str(parsed_args.get("reason", "Declared infeasible by agent."))
                    termination_reason = "declared_infeasible"
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": "Recorded infeasible declaration."})
                    tc_log["status"] = "declared_infeasible"
                    turn_rec["tool_calls"].append(tc_log)
                    break

                if fn_name in _READ_TOOLS:
                    read_queries_used += 1
                    read_key = json.dumps([fn_name, parsed_args], sort_keys=True)
                    cached = read_results.get(read_key)
                    if cached is not None:
                        cached_turn, cached_result = cached
                        sim_res = {
                            **cached_result,
                            "unchanged_since_turn": cached_turn,
                            "observation_status": "This exact query was already answered at the current checkpoint. Use the result or change the query parameters.",
                        }
                    elif fn_name == "get_scene_state":
                        sim_res = self.sim.scene_state(include_image=True)
                    elif fn_name == "get_object_details":
                        sim_res = self.sim.object_details(str(parsed_args.get("object_id", "")))
                    elif fn_name in _TREE_READS and self.use_tree:
                        sim_res = self.sim.trajectory(_TREE_READS[fn_name], **parsed_args)
                    else:
                        sim_res = self.sim.compute_geometry(
                            op=str(parsed_args.get("op", "")),
                            params=parsed_args.get("params") or {},
                        )
                    img_b64 = sim_res.pop("head_rgb_b64", None)
                    if cached is None:
                        read_results[read_key] = (turn_idx, sim_res)
                    add_observation(turn_idx, tc_log, sim_res, img_b64)
                    tc_log["status"] = "cached" if cached is not None else "ok"
                    turn_rec["tool_calls"].append(tc_log)
                    continue

                if fn_name in _ACTION_TOOLS or fn_name == "try_motion_alternatives" or (
                    self.use_tree and fn_name in {"checkout_trajectory", "edit_trajectory"}
                ):
                    if action_ops_used >= action_limit:
                        msg = (
                            f"Action/rollback budget exhausted (0/{self.max_action_ops} remaining). "
                            "Call `declare_infeasible` with an objective summary."
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                        tc_log["status"] = "budget_exhausted"
                        turn_rec["tool_calls"].append(tc_log)
                        continue

                    if fn_name == "try_motion_alternatives":
                        sim_res = try_alternatives(turn_idx, tc_log, parsed_args)
                    elif fn_name == "checkout_trajectory":
                        target = parsed_args.get("node_id")
                        sim_res = checkout(target) if isinstance(target, int) else {"ok": False, "error": "Provide an integer node_id."}
                    elif fn_name == "edit_trajectory":
                        try:
                            sim_res = edit(parsed_args, tc_log)
                        except (KeyError, TypeError, ValueError) as error:
                            sim_res = {"ok": False, "error": f"Invalid trajectory edit: {error}"}
                    else:
                        sim_res = perform_action(fn_name, parsed_args)
                    if sim_res.get("ok") or sim_res.get("node_id") is not None or (
                        sim_res.get("rolled_back")
                        and fn_name == "grasp_object"
                    ):
                        read_results.clear()

                    img_b64 = sim_res.pop("head_rgb_b64", None)
                    chk = bool((sim_res.get("scene_state") or {}).get("check_success", False))
                    goals = tc_log.get("edit_goals", [])
                    if chk and self.use_tree and sim_res.get("active_node", 0) != 0:
                        goals.append((sim_res["active_node"], sim_res["stack_depth"], sim_res.get("trajectory_ticks", 0)))
                    if goals:
                        if not candidates:
                            action_limit = action_ops_used + self.refine_actions
                            turn_limit = turn_idx + self.refine_turns
                        for node, steps, ticks in goals:
                            candidates[node] = (steps, ticks)
                        pass1_success = True
                        sim_res["successful_candidates"] = list(candidates)
                    sim_res["action_budget_remaining"] = f"{action_limit - action_ops_used}/{action_limit}"
                    add_observation(turn_idx, tc_log, sim_res, img_b64)
                    tc_log.update(
                        {
                            "status": "ok" if sim_res.get("ok") else "failed_rolled_back",
                            "stack_depth": sim_res.get("stack_depth"),
                            "check_success": chk,
                            "error": sim_res.get("error"),
                            "elapsed_sec": sim_res.get("elapsed_sec"),
                        }
                    )
                    turn_rec["tool_calls"].append(tc_log)

                    if chk:
                        pass1_success = True
                        termination_reason = "pass1_check_success"
                        if not self.use_tree:
                            break
                    continue

                err_msg = f"Unknown tool '{fn_name}'."
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                tc_log["status"] = "unknown_tool"
                turn_rec["tool_calls"].append(tc_log)

            trace_turns.append(turn_rec)
            tc_brief = ", ".join(
                f"{c['name']}:{c.get('status')}(st={c.get('stack_depth')},ok={c.get('check_success')})"
                for c in turn_rec["tool_calls"]
            )
            print(
                f"    {self.log_prefix}[Turn {turn_idx}] {latency:.1f}s | tok={usage.get('prompt_tokens',0)}+{usage.get('completion_tokens',0)} | "
                f"ops={action_ops_used}/{action_limit} | {tc_brief}",
                flush=True,
            )

        # Pass 2: Clean Contiguous Recording ONLY if Pass 1 succeeded!
        pass2_res: Optional[Dict[str, Any]] = None
        replayed_candidates = []
        traj_path = out_dir / "rescue_traj.pt"
        preview_path = out_dir / "rescue_preview.mp4"
        if pass1_success:
            ranked = sorted(candidates, key=candidates.get)
            if submitted_node is not None:
                ranked.remove(submitted_node)
                ranked.insert(0, submitted_node)
            elif ranked:
                termination_reason = "refinement_budget_candidate"
            for node in ranked or [None]:
                if node is not None:
                    restored = self.sim.trajectory("checkout", node_id=node)
                    if not restored.get("ok"):
                        replayed_candidates.append({"node": node, "error": restored.get("error")})
                        continue
                pass2_res = self.sim.record_clean(
                    save_freq=save_freq,
                    save_traj_path=str(traj_path),
                    preview_video_path=str(preview_path if node is None else out_dir / "replays" / str(node) / preview_path.name),
                    base_video_path=str(episode_dir / "full_video.mp4"),
                    metadata={
                        "episode_name": episode_dir.name,
                        "track": track,
                        "instruction": instruction,
                        "inspector_diagnosis": inspector_diagnosis,
                        "trajectory_node": node,
                    },
                )
                if node is not None:
                    replayed_candidates.append({"node": node, "passed": bool(pass2_res.get("hard_gate_passed")), "error": pass2_res.get("replay_error")})
                if pass2_res.get("hard_gate_passed"):
                    final_node = node
                    break
            pass2_res = pass2_res or {}
            if not pass2_res.get("hard_gate_passed"):
                termination_reason = (
                    "pass2_quality_rejected" if pass2_res.get("trajectory_quality_failures")
                    else "pass2_hard_gate_failed"
                )

        # Save conversation_trace.json
        conv_archive = {
            "episode_name": episode_dir.name,
            "task_name": task_name,
            "seed": seed,
            "track": track,
            "t_start": int(t_start),
            "model": self.model,
            "thinking_disabled": self.disable_thinking,
            "media_mode": "video" if self.video_feedback else "image",
            "termination_reason": termination_reason,
            "total_tokens": total_tokens,
            "total_api_sec": round(total_api_sec, 3),
            "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
            "turns": trace_turns,
        }
        (out_dir / "conversation_trace.json").write_text(
            json.dumps(conv_archive, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Save result.json
        result: Dict[str, Any] = {
            "episode_name": episode_dir.name,
            "task_name": task_name,
            "seed": seed,
            "instruction": instruction,
            "track": track,
            "t_start": int(t_start),
            "model": self.model,
            "termination_reason": termination_reason,
            "declared_infeasible_reason": declared_infeasible_reason,
            "exploration_action_ops": action_ops_used,
            "truncated_turns": truncated_turns,
            "read_queries_used": read_queries_used,
            "explicit_rollbacks": rollback_count,
            "auto_plan_rollbacks": auto_rollback_count,
            "pass1_check_success": pass1_success,
            "pass2_plan_success": bool(pass2_res.get("pass2_plan_success")) if pass2_res else False,
            "pass2_check_success": bool(pass2_res.get("pass2_check_success")) if pass2_res else False,
            "pass2_integrity_passed": bool(pass2_res.get("integrity_passed")) if pass2_res else False,
            "pass2_integrity_errors": pass2_res.get("integrity_errors", []) if pass2_res else [],
            "pass2_quality_passed": bool(pass2_res.get("trajectory_quality_passed")) if pass2_res else False,
            "pass2_quality_failures": pass2_res.get("trajectory_quality_failures", []) if pass2_res else [],
            "pass2_replay_error": pass2_res.get("replay_error") if pass2_res else None,
            "pass2_replay_mode": pass2_res.get("replay_mode") if pass2_res else None,
            "pass2_used_fresh_reset_fallback": bool(pass2_res.get("used_fresh_reset_fallback", False)) if pass2_res else False,
            "hard_gate_passed": bool(pass2_res.get("hard_gate_passed")) if pass2_res else False,
            "clean_steps": int(pass2_res.get("clean_steps", 0)) if pass2_res else 0,
            "recorded_frames": int(pass2_res.get("num_frames", 0)) if pass2_res else 0,
            "clean_tool_trace": pass2_res.get("clean_tool_trace", []) if pass2_res else [],
            "submitted_node": submitted_node,
            "exported_node": final_node,
            "refinement_candidates": candidates,
            "candidate_replays": replayed_candidates,
            "saved_traj_path": pass2_res.get("saved_traj_path") if pass2_res else None,
            "preview_video_path": pass2_res.get("preview_video_path") if pass2_res else None,
            "total_tokens": total_tokens,
            "total_api_sec": round(total_api_sec, 3),
            "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
        }
        _save_result(out_dir / "result.json", result)
        return result


def _resolve_worker_urls(
    sim_url: str,
    sim_urls: Optional[List[str]] = None,
    workers_json_path: Optional[Path] = None,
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
                print(
                    f"[RUABatch] Worker READY: {u} | gpu={h.get('gpu_name')} | "
                    f"vram_alloc={h.get('vram_alloc_gb')}GB | mode={h.get('mode')}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[RUABatch] WARNING: Worker {u} failed /health: {exc}", flush=True)
    if not healthy:
        raise RuntimeError(f"No healthy SimServer workers available from {urls}")
    return healthy


def run_batch(
    rollout_dir: Path,
    inspector_summary_path: Path,
    output_dir: Path,
    sim_url: str = "http://127.0.0.1:18102",
    sim_urls: Optional[List[str]] = None,
    workers_json_path: Optional[Path] = None,
    api_config_path: Path = ETUDE_ROOT / "configs/api.yaml",
    model: str = "deepseek-flash",
    max_tokens: int = 16384,
    max_action_ops: int = 30,
    max_total_turns: int = 60,
    save_freq: int = 15,
    episodes: Optional[List[str]] = None,
    tracks: Optional[List[str]] = None,
    disable_thinking: bool = False,
    use_tree: bool = False,
    video_feedback: bool = False,
    include_upstream_unrecoverable: bool = False,
    refine_actions: int = 8,
    refine_turns: int = 12,
) -> Dict[str, Any]:
    """Run causal prevention with a -6/-16 fallback, and gated in-place recovery."""
    t_batch0 = time.perf_counter()
    rollout_dir = Path(rollout_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tracks_set = set(tracks or ["causal_prevention", "inplace_recovery"])

    worker_urls = _resolve_worker_urls(
        sim_url=sim_url,
        sim_urls=sim_urls,
        workers_json_path=workers_json_path,
    )
    num_workers = len(worker_urls)
    print(f"[RUABatch] Launching {num_workers} concurrent SimServer workers with shared API cooldown.", flush=True)

    insp = json.loads(Path(inspector_summary_path).read_text(encoding="utf-8"))
    ep_records = insp["episodes"]
    if episodes is not None:
        ep_records = [e for e in ep_records if e["episode_name"] in episodes]

    summary_entries: List[Dict[str, Any]] = []
    runnable_jobs: List[Tuple[int, str, Dict[str, Any]]] = []  # (priority, track, ep_rec)

    for ep_rec in ep_records:
        ep_name = ep_rec["episode_name"]
        rp = ep_rec.get("recovery_path") or {}
        t_now = int(ep_rec["t_now"])
        feas = str(rp.get("recovery_feasibility", "uncertain"))

        if "inplace_recovery" in tracks_set:
            if feas == "unrecoverable" and not include_upstream_unrecoverable:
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
                _save_result(out_t2 / "result.json", skip_res)
                print(f"[Track 2 SKIP] {ep_name} | upstream_feasibility=unrecoverable @ t_now={t_now}", flush=True)
                summary_entries.append(skip_res)
            else:
                # Longest-job-first scheduling: schedule harder uncertain Track 2 jobs earliest to minimize makespan
                pri = 0 if feas == "uncertain" else 1
                runnable_jobs.append((pri, "inplace_recovery", ep_rec))

        if "causal_prevention" in tracks_set:
            runnable_jobs.append((2, "causal_prevention", ep_rec))

    runnable_jobs.sort(key=lambda x: (x[0], x[2]["episode_name"]))

    worker_queue: queue.Queue[str] = queue.Queue()
    for u in worker_urls:
        worker_queue.put(u)
    summary_lock = threading.Lock()
    model_cooldown = ModelCooldown()

    def _execute_job(job: Tuple[int, str, Dict[str, Any]]) -> Dict[str, Any]:
        _, track, ep_rec = job
        ep_name = ep_rec["episode_name"]
        ep_dir = rollout_dir / ep_name
        cp = ep_rec.get("causal_path") or {}
        rp = ep_rec.get("recovery_path") or {}
        t_cause = int(cp["t_cause"])
        t_now = int(ep_rec["t_now"])
        feas = str(rp.get("recovery_feasibility", "uncertain"))

        w_url = worker_queue.get()
        w_port = w_url.rsplit(":", 1)[-1]
        ep_short = ep_name.split("_seed")[0]
        t_short = "T1" if track == "causal_prevention" else "T2"
        prefix = f"[W:{w_port}|{ep_short}:{t_short}] "
        try:
            agent = PrivilegedRUAAgent(
                api_config_path=api_config_path,
                sim_url=w_url,
                model_override=model,
                max_tokens=max_tokens,
                max_action_ops=max_action_ops,
                max_total_turns=max_total_turns,
                log_prefix=prefix,
                disable_thinking=disable_thinking,
                use_tree=use_tree,
                video_feedback=video_feedback,
                refine_actions=refine_actions,
                refine_turns=refine_turns,
                model_cooldown=model_cooldown,
            )

            if track == "causal_prevention":
                t_start_1 = max(0, t_cause - _CAUSAL_INITIAL_LEAD)
                out_t1 = output_dir / ep_name / "causal_prevention"
                print(f"{prefix}START t_cause={t_cause} -> t_start={t_start_1}", flush=True)
                res1 = agent.rescue_single_attempt(
                    episode_dir=ep_dir,
                    out_dir=out_t1 / f"attempt_minus{_CAUSAL_INITIAL_LEAD}" if use_tree else out_t1,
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
                        if not use_tree:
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
                            out_dir=out_t1 / f"attempt_minus{_CAUSAL_RETRY_LEAD}" if use_tree else out_t1,
                            track="causal_prevention",
                            t_start=t_start_retry,
                            inspector_diagnosis=ep_rec,
                            save_freq=save_freq,
                        )
                res1["t_cause_upstream"] = t_cause
                res1[f"retried_minus{_CAUSAL_RETRY_LEAD}"] = retried
                res1["worker_url"] = w_url
                if first_attempt_summary is not None:
                    res1["attempt1_summary"] = first_attempt_summary
                _save_result(out_t1 / "result.json", res1)
                print(
                    f"{prefix}DONE | t_start={res1['t_start']} (retry={retried}) | "
                    f"explore={res1['exploration_action_ops']} -> clean={res1['clean_steps']} | "
                    f"rb={res1['explicit_rollbacks']}+{res1['auto_plan_rollbacks']} | "
                    f"P1={res1['pass1_check_success']} P2={res1['pass2_check_success']} GATE={res1['hard_gate_passed']} | "
                    f"frames={res1['recorded_frames']} | wall={res1['total_wall_sec']}s",
                    flush=True,
                )
                return res1

            out_t2 = output_dir / ep_name / "inplace_recovery"
            out_t2.mkdir(parents=True, exist_ok=True)
            print(f"{prefix}START feas={feas} -> t_start=t_now={t_now}", flush=True)
            res2 = agent.rescue_single_attempt(
                episode_dir=ep_dir,
                out_dir=out_t2,
                track="inplace_recovery",
                t_start=t_now,
                inspector_diagnosis=ep_rec,
                save_freq=save_freq,
            )
            res2["upstream_feasibility"] = feas
            res2["skipped"] = False
            res2["worker_url"] = w_url
            _save_result(out_t2 / "result.json", res2)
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
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        future_map = {pool.submit(_execute_job, j): j for j in runnable_jobs}
        for fut in as_completed(future_map):
            try:
                res = fut.result()
            except (RuntimeError, requests.RequestException) as exc:
                _, track, record = future_map[fut]
                res = {
                    "episode_name": record["episode_name"], "task_name": record["task_name"],
                    "seed": record["seed"], "track": track, "model": model,
                    "termination_reason": "execution_error", "error": str(exc),
                    "hard_gate_passed": False, "clean_steps": 0, "recorded_frames": 0,
                }
                if isinstance(exc, ModelGatewayError):
                    res["api_error"] = {"http_status": exc.status or None, "kind": exc.kind}
                    if isinstance(exc, ModelGatewayThrottled):
                        res["api_error"]["retry_after_sec"] = exc.retry_after_s
                path = output_dir / res["episode_name"] / track / "result.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                _save_result(path, res)
                print(f"[RUABatch] {res['episode_name']} {track} execution error: {exc}", flush=True)
            with summary_lock:
                summary_entries.append(res)

    batch_wall_sec = round(time.perf_counter() - t_batch0, 2)

    # Merge into rua_summary.json cleanly (preserving previously run episodes if partial run)
    sum_path = output_dir / "rua_summary.json"
    existing_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if sum_path.exists():
        old = json.loads(sum_path.read_text(encoding="utf-8"))
        for r in old.get("results", []):
            existing_by_key[(r["episode_name"], r["track"])] = r
    for r in summary_entries:
        existing_by_key[(r["episode_name"], r["track"])] = r
    merged = sorted(existing_by_key.values(), key=lambda x: (x["track"], x["episode_name"]))

    t1_list = [r for r in merged if r["track"] == "causal_prevention"]
    t2_list = [r for r in merged if r["track"] == "inplace_recovery"]
    sum_individual_wall = round(sum(float(r.get("total_wall_sec", 0.0) or 0.0) for r in merged), 2)
    summary_out = {
        "model": model,
        "trajectory_tree": use_tree,
        "media_mode": "video" if video_feedback else "image",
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
    sum_path.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[RUABatch DONE] Track1={summary_out['track1_passed']}/{summary_out['track1_total']} | "
        f"Track2={summary_out['track2_passed']}/{summary_out['track2_attempted']} "
        f"(skipped={summary_out['track2_skipped']}) | batch_wall={batch_wall_sec}s "
        f"(sum_wall={sum_individual_wall}s, speedup={summary_out['concurrency_speedup']}x) | summary={sum_path}",
        flush=True,
    )
    return summary_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Task-Agnostic Privileged RUA VLM Agent Runner (Concurrent Pool)")
    parser.add_argument("--rollout-dir", type=str, required=True)
    parser.add_argument("--inspector-summary", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--sim-url", type=str, default="http://127.0.0.1:18102")
    parser.add_argument("--sim-urls", nargs="+", default=None)
    parser.add_argument("--workers-json", type=str, default=str(ETUDE_ROOT / "outputs/sim_workers.json"))
    parser.add_argument("--api-config", type=str, default=str(ETUDE_ROOT / "configs/api.yaml"))
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-action-ops", type=int, default=30)
    parser.add_argument("--max-total-turns", type=int, default=60)
    parser.add_argument("--save-freq", type=int, default=15)
    parser.add_argument("--episodes", nargs="+", default=None)
    parser.add_argument("--tracks", nargs="+", default=None)
    parser.add_argument("--disable-thinking", action="store_true", help="Use the provider's direct tool-calling mode")
    parser.add_argument("--trajectory-tree", action="store_true")
    parser.add_argument("--video-feedback", action="store_true")
    parser.add_argument("--include-upstream-unrecoverable", action="store_true")
    parser.add_argument("--refine-actions", type=int, default=8)
    parser.add_argument("--refine-turns", type=int, default=12)
    args = parser.parse_args()

    run_batch(
        rollout_dir=Path(args.rollout_dir),
        inspector_summary_path=Path(args.inspector_summary),
        output_dir=Path(args.output_dir),
        sim_url=args.sim_url,
        sim_urls=args.sim_urls,
        workers_json_path=Path(args.workers_json) if args.workers_json else None,
        api_config_path=Path(args.api_config),
        model=args.model,
        max_tokens=args.max_tokens,
        max_action_ops=args.max_action_ops,
        max_total_turns=args.max_total_turns,
        save_freq=args.save_freq,
        episodes=args.episodes,
        tracks=args.tracks,
        disable_thinking=args.disable_thinking,
        use_tree=args.trajectory_tree,
        video_feedback=args.video_feedback,
        include_upstream_unrecoverable=args.include_upstream_unrecoverable,
        refine_actions=args.refine_actions,
        refine_turns=args.refine_turns,
    )


if __name__ == "__main__":
    main()
