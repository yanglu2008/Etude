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
from etude.serving.vlm_http import ModelGatewayThrottled, check_model_response, limit_deepseek_flash_images
from .agent_tools import RUA_SYSTEM_PROMPT, RUA_TOOL_SCHEMAS

ETUDE_ROOT = Path(__file__).resolve().parents[3]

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
_READ_TOOLS = frozenset({"get_scene_state", "get_object_details", "compute_geometry"})


def _compact_tool_result(result: Dict[str, Any], discarded: bool) -> Dict[str, Any]:
    keys = (
        "ok", "error", "rolled_back", "rolled_back_to", "dropped_steps", "step_idx",
        "stack_depth", "check_success", "planning_failure", "object_id", "model_name",
        "arm", "reachable", "num_feasible", "pre_grasp_feasible", "requires_held_object", "grasp_contact",
        "unchanged_since_turn", "observation_status",
    )
    compact = {key: result[key] for key in keys if key in result}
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
    if not compact:
        compact["observation"] = "Earlier geometry result. Query again if needed."
    return compact


def _request_messages(
    messages: List[Dict[str, Any]], observations: Dict[int, Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Keep protocol pairing and recent observations while compacting old tool results."""
    live = [entry for entry in observations.values() if not entry["discarded"]]
    recent_turns = set(sorted({entry["turn"] for entry in live})[-2:])
    state_turns = set(sorted({entry["turn"] for entry in live if entry["image"]})[-2:])
    request = list(messages)
    compacted = 0
    for index, entry in observations.items():
        discarded = entry["discarded"]
        has_scene = "scene_state" in entry["result"]
        keep = entry["turn"] in (state_turns if has_scene else recent_turns)
        if discarded or not keep:
            content = json.dumps(_compact_tool_result(entry["result"], discarded), ensure_ascii=False)
            request[index] = {**request[index], "content": content}
            compacted += 1
    image_count = sum(
        item.get("type") == "image_url"
        for msg in request if isinstance(msg.get("content"), list)
        for item in msg["content"]
    )
    return request, {"images": image_count, "compacted_tool_results": compacted}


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
        self, messages: List[Dict[str, Any]], tool_choice: str = "auto", *,
        turn: Optional[int] = None, t_start: Optional[int] = None,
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
                        diagnostics.record(endpoint, payload, turn=turn, t_start=t_start, attempt=attempt,
                                           kind="http_error", detail=resp.text, response=resp)
                    check_model_response(resp)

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
                        if diagnostics and chunk.get("error"):
                            diagnostics.record(endpoint, payload, turn=turn, t_start=t_start, attempt=attempt,
                                               kind="stream_error", detail=json.dumps(chunk["error"]), response=resp)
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
                last_err = exc
                wait = max(getattr(exc, "retry_after_s", 0.0), min(30.0, 2.0 * (2 ** (attempt - 1)))) + random.uniform(0.2, 1.5)
                if diagnostics and (response is None or response.ok):
                    diagnostics.record(endpoint, payload, turn=turn, t_start=t_start, attempt=attempt,
                                       kind=type(exc).__name__, detail=str(exc), response=response)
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
            f"Start by inspecting `get_object_details` for the relevant objects so you know their exact contact/functional points and descriptions, then execute clean actions to reach `check_success == True`."
        )

        turn0_blocks: List[Dict[str, Any]] = []
        if init_img_b64:
            turn0_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{init_img_b64}"}})
        turn0_blocks.append({"type": "text", "text": turn0_text})

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": RUA_SYSTEM_PROMPT},
            {"role": "user", "content": turn0_blocks},
        ]
        observations: Dict[int, Dict[str, Any]] = {}
        read_results: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        current_depth = 0

        def archive_image(filename: str, encoded: Optional[str]) -> Optional[str]:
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
            new_depth = result.get("stack_depth", current_depth)
            if result.get("ok") and "rolled_back_to" in result:
                for entry in observations.values():
                    if entry["depth"] > new_depth and entry["discarded"] is False:
                        entry["discarded"] = True
                        entry["log"]["discarded_by_rollback_at_turn"] = turn
            current_depth = new_depth
            observations[len(messages)] = {
                "turn": turn, "depth": current_depth, "discarded": False, "result": result,
                "image": bool(image), "log": log,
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
                "image": archive_image("turn00_takeover.jpg", init_img_b64),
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

        if pass1_success:
            termination_reason = "already_succeeded_at_t_start"

        for turn_idx in range(1, self.max_total_turns + 1):
            if pass1_success or declared_infeasible_reason is not None:
                break
            if action_ops_used >= self.max_action_ops:
                termination_reason = "action_budget_exhausted"
                break

            request, context_metrics = _request_messages(messages, observations)
            tool_choice = "required" if consecutive_length_trunc else "auto"
            resp, latency = self._call_chat_stream(request, tool_choice=tool_choice, turn=turn_idx, t_start=t_start)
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
                "tool_choice": tool_choice,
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

                if fn_name == "declare_infeasible":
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
                    tc_log["result_summary"] = sim_res if fn_name != "get_scene_state" else {
                        "stack_depth": sim_res.get("stack_depth"),
                        "check_success": (sim_res.get("scene_state") or {}).get("check_success"),
                    }
                    turn_rec["tool_calls"].append(tc_log)
                    continue

                if fn_name in _ACTION_TOOLS:
                    if action_ops_used >= self.max_action_ops:
                        msg = (
                            f"Action/rollback budget exhausted (0/{self.max_action_ops} remaining). "
                            "Call `declare_infeasible` with an objective summary."
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                        tc_log["status"] = "budget_exhausted"
                        turn_rec["tool_calls"].append(tc_log)
                        continue

                    action_ops_used += 1
                    if fn_name == "rollback":
                        rollback_count += 1
                        sim_res = self.sim.rollback(int(parsed_args.get("to_step", 0)))
                    else:
                        sim_res = self.sim.exec_tool(fn_name, parsed_args)
                        if sim_res.get("rolled_back"):
                            auto_rollback_count += 1
                    if sim_res.get("ok"):
                        read_results.clear()

                    img_b64 = sim_res.pop("head_rgb_b64", None)
                    chk = bool((sim_res.get("scene_state") or {}).get("check_success", False))
                    sim_res["action_budget_remaining"] = f"{self.max_action_ops - action_ops_used}/{self.max_action_ops}"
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
                f"ops={action_ops_used}/{self.max_action_ops} | {tc_brief}",
                flush=True,
            )

        # Pass 2: Clean Contiguous Recording ONLY if Pass 1 succeeded!
        pass2_res: Optional[Dict[str, Any]] = None
        traj_path = out_dir / "rescue_traj.pt"
        preview_path = out_dir / "rescue_preview.mp4"
        if pass1_success:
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

        # Save conversation_trace.json
        conv_archive = {
            "episode_name": episode_dir.name,
            "task_name": task_name,
            "seed": seed,
            "track": track,
            "t_start": int(t_start),
            "model": self.model,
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
            "pass2_replay_error": pass2_res.get("replay_error") if pass2_res else None,
            "pass2_replay_mode": pass2_res.get("replay_mode") if pass2_res else None,
            "pass2_used_fresh_reset_fallback": bool(pass2_res.get("used_fresh_reset_fallback", False)) if pass2_res else False,
            "hard_gate_passed": bool(pass2_res.get("hard_gate_passed")) if pass2_res else False,
            "clean_steps": int(pass2_res.get("clean_steps", 0)) if pass2_res else 0,
            "recorded_frames": int(pass2_res.get("num_frames", 0)) if pass2_res else 0,
            "clean_tool_trace": pass2_res.get("clean_tool_trace", []) if pass2_res else [],
            "saved_traj_path": pass2_res.get("saved_traj_path") if pass2_res else None,
            "preview_video_path": pass2_res.get("preview_video_path") if pass2_res else None,
            "total_tokens": total_tokens,
            "total_api_sec": round(total_api_sec, 3),
            "total_wall_sec": round(time.perf_counter() - t_wall0, 3),
        }
        (out_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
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
    api_keys_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Track 1 (causal_prevention with -6/-16 fallback) and Track 2 (inplace_recovery gated) with TRUE end-to-end concurrency."""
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
    print(f"[RUABatch] Launching true end-to-end concurrent pool with {num_workers} SimServer worker(s) (NO API lock).", flush=True)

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
            if feas == "unrecoverable":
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
                (out_t2 / "result.json").write_text(
                    json.dumps(skip_res, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"[Track 2 SKIP] {ep_name} | upstream_feasibility=unrecoverable @ t_now={t_now}", flush=True)
                summary_entries.append(skip_res)
            else:
                # Longest-job-first scheduling: schedule harder uncertain Track 2 jobs earliest to minimize makespan
                pri = 0 if feas == "uncertain" else 1
                runnable_jobs.append((pri, "inplace_recovery", ep_rec))

        if "causal_prevention" in tracks_set:
            runnable_jobs.append((2, "causal_prevention", ep_rec))

    runnable_jobs.sort(key=lambda x: (x[0], x[2]["episode_name"]))
    api_keys = load_rua_api_keys(api_keys_path) if api_keys_path is not None else ()
    pending = RUAJobQueue(runnable_jobs, api_keys, output_dir / "api_dispatch.jsonl")

    worker_queue: queue.Queue[str] = queue.Queue()
    for u in worker_urls:
        worker_queue.put(u)
    summary_lock = threading.Lock()

    def _execute_job(job: Tuple[int, str, Dict[str, Any]], api_key: Optional[RUAApiKey]) -> Dict[str, Any]:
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
            diagnostics = RUAApiDiagnostics(output_dir / ep_name / track / "api_errors.jsonl", api_key) if api_key else None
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
                t_start_1 = max(0, t_cause - 6)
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
                    t_start_retry = max(0, t_cause - 16)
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
                        att1_dir = out_t1 / "attempt1_minus6"
                        att1_dir.mkdir(parents=True, exist_ok=True)
                        for fname in ("result.json", "conversation_trace.json", "observations"):
                            src_f = out_t1 / fname
                            if src_f.is_dir():
                                shutil.copytree(src_f, att1_dir / fname, dirs_exist_ok=True)
                            elif src_f.is_file():
                                shutil.copy2(src_f, att1_dir / fname)
                        print(
                            f"{prefix}RETRY attempt 1 failed ({res1['termination_reason']}); retrying at t_start={t_start_retry} (t_cause-16)",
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
                res1["retried_minus16"] = retried
                res1["worker_url"] = w_url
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
        except (RuntimeError, requests.RequestException) as exc:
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

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = [pool.submit(_run_next_job) for _ in runnable_jobs]
        for fut in as_completed(futures):
            with summary_lock:
                summary_entries.append(fut.result())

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
    parser.add_argument("--api-keys", type=Path, help="Private file with numbered API keys rotated in dequeue order")
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-action-ops", type=int, default=30)
    parser.add_argument("--max-total-turns", type=int, default=60)
    parser.add_argument("--save-freq", type=int, default=15)
    parser.add_argument("--episodes", nargs="+", default=None)
    parser.add_argument("--tracks", nargs="+", default=None)
    args = parser.parse_args()

    run_batch(
        rollout_dir=Path(args.rollout_dir),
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
    )


if __name__ == "__main__":
    main()
