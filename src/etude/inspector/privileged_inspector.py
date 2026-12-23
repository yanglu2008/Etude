"""Option A: Lean Single-Stage Privileged Causal Inspector (`step <= t_now` ONLY, 100% Task-Agnostic).

Eliminates the brittle Stage-1 blind contact-sheet review and schema bloat while injecting
100% task-agnostic privileged simulator physics (`<= t_now`: exact contacts, finger-opening
command-vs-actual checks, in-gripper relative slip/pivot, object pose/up_z) plus on-demand
multi-view wrist camera zooming (`head` + `left_wrist` + `right_wrist`).
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import requests
import yaml
from PIL import Image, ImageDraw

from etude.serving.rua_api import RUAApiKey, RUAJobQueue, load_rua_api_keys
from etude.serving.vlm_http import ModelGatewayThrottled, check_model_response

from .physics_timeline import (
    format_event_timeline,
    format_objects_table,
    format_physics_window_table,
    open_causal_physics_provider,
)
from .trajectory_db import TrajectoryDatabase, render_step_watermark

ETUDE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_MAX_QUERIES = 12
MAX_IMAGES_PER_REQUEST = 10
_PLOT_LOCK = threading.Lock()


SYSTEM_PROMPT = """You are an expert robotic manipulation failure analyst inspecting a FAILED bimanual tabletop manipulation episode using a strictly causal offline privileged trajectory database (`step <= t_now` ONLY; no future state after `t_now` exists).

## Available Tools & Query Budget
You share a query budget across `inspect_frames` and `inspect_physics` (shown in the initial message).
- `submit_diagnosis` is separate and does NOT consume a query attempt.
- All queries are hard-clamped to `step <= t_now`.

## Core Investigation Workflow
1. Read `instruction`, the **Discovered Objects Table** (`step=0` vs `t_now`), and the **Chronological Physical Event Timeline (`<= t_now`)**, together with the `head` overview sheet and the 3-camera `t_now` strip.
2. **Prioritize the PRIMARY Root Cause (First Physical Departure)**:
   - Do NOT jump straight to late symptoms (such as a late gripper opening, late withdrawal, or late stall retries) if an earlier physical anomaly already broke the grasp, orientation, alignment, or support!
   - Pay close attention to early physical events in the timeline:
     - `IN_GRIPPER_SLIP_OR_PIVOT`: an object shifting/rotating inside a closed gripper (e.g., collision pivot, wedging, rim slip) often precedes later release or stall by 20–80 steps.
     - `GRIP_CMD` with `CMD/ACTUAL MISMATCH`: commanded open/close diverging from actual finger opening indicates jamming/wedging.
     - `UNHELD_DROP_OR_DISTURBANCE` or `OBJ_CONTACT_ON/OFF`: premature release, knock-over, or lost support.
     - `ARM_MOTION_SPIKE`: abrupt joint jumps coinciding with collision or slip.
   - Whenever the head camera is occluded by an arm during a suspected event, call `inspect_frames(..., include_wrists=True)` to inspect unoccluded `[head | left_wrist | right_wrist]` close-ups, and call `inspect_physics(start, end, stride=1)` to verify exact step-by-step timing.
3. **Ground `t_cause` Strictly in Evidence**:
   - Choose `t_cause` (`0 <= t_cause < t_now`) at the **latest controllable step right BEFORE the primary root-cause disruption** where a preventive intervention could cleanly avoid the failure (not 60 steps after the object already slipped/wedged/fell, and not arbitrarily early before the error began).
   - **Pre-Closure Root Cause for Flawed Grasps / Closed-Gripper Slips**: If a later `IN_GRIPPER_SLIP_OR_PIVOT` or failed lift is caused by an earlier off-center, single-finger, or unstable `GRIP_CMD CLOSE` while the target object is still resting on its support surface (before lift-off), anchor `t_cause` right BEFORE that flawed `CLOSE` command (while the gripper is still open and alignment can be corrected cleanly), rather than waiting for the later lift/slip onset.
   - Use a concise, evidence-grounded generic `snake_case` `failure_mechanism`, such as:
     `collision_or_knock_over`, `slip_while_gripper_closed`, `premature_gripper_release`, `missed_grasp`, `misaligned_placement`, `off_center_or_unstable_grasp`, `failed_handoff`, `workspace_obstruction`.
4. **Decoupled In-Place Recovery Assessment (`recovery_path` at `t_now`)**:
   - Judge ONLY the physical state AT `t_now` using BOTH the 3-camera `t_now` strip AND the privileged `Objects Table` (`pos@t_now`, `up_z@t_now`, `contacts@t_now`):
     - `"recoverable"`: Target object(s) are inside the reachable open tabletop workspace in a normal, stable pose with clear approach space.
     - `"uncertain"`: Target object(s) remain on/against the tabletop but are tipped/tilted (`up_z` far from `1.0`), inverted, wedged/close to fixtures, or near the far table edge, requiring downstream privileged planner verification.
     - `"unrecoverable"`: Target object(s) have fallen OFF the table, are completely absent, or are irreversibly trapped with zero gripper clearance.
   - Keep `recovery_rationale` strictly consistent with the observed 3-camera view and `up_z@t_now` / `contacts@t_now`.
   - Set `recovery_think` to `null` if `"unrecoverable"`, otherwise give a concise in-place recovery direction grounded in `t_now`.

Keep reasoning concise and call tools directly. Once the primary root cause and `t_now` state are verified, call `submit_diagnosis`."""


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_frames",
            "description": (
                "Inspect watermarked camera frames within [start_step, end_step] (hard-clamped <= t_now). "
                "Set include_wrists=False for up to 6 head-camera frames (fast), or include_wrists=True for up to 4 steps "
                "rendered as unoccluded [head | left_wrist | right_wrist] strips. Consumes 1 query attempt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_step": {"type": "integer"},
                    "end_step": {"type": "integer"},
                    "num_frames": {"type": "integer", "minimum": 1, "maximum": 6},
                    "include_wrists": {
                        "type": "boolean",
                        "description": "True to render [head | left_wrist | right_wrist] strips (max 4 steps) to resolve occlusion.",
                    },
                },
                "required": ["start_step", "end_step"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_physics",
            "description": (
                "Fetch step-by-step privileged telemetry within [start_step, end_step] (hard-clamped <= t_now): "
                "left/right gripper cmd vs actual opening, arm joint dL2, dynamic object z/up_z, in-gripper relative drift, "
                "and exact finger/table/object contacts. Consumes 1 query attempt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_step": {"type": "integer"},
                    "end_step": {"type": "integer"},
                    "stride": {"type": "integer", "minimum": 1},
                },
                "required": ["start_step", "end_step"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_diagnosis",
            "description": "Submit the final decoupled dual-track diagnosis. Does NOT consume a query attempt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "causal_path": {
                        "type": "object",
                        "properties": {
                            "t_cause": {"type": "integer", "description": "Latest controllable step right before the primary root-cause disruption (< t_now)."},
                            "failure_event_window": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "minItems": 2,
                                "maxItems": 2,
                                "description": "[event_start, event_end] bracketing the primary disruption (<= t_now).",
                            },
                            "failure_mechanism": {"type": "string"},
                            "evidence_summary": {"type": "string", "description": "2-3 concise factual sentences citing exact step numbers, visual observations, and physics telemetry."},
                            "counterfactual_think": {"type": "string", "description": "Concise physical reflection at t_cause: current state, counterfactual failure consequence, and preventive action."},
                        },
                        "required": [
                            "t_cause",
                            "failure_event_window",
                            "failure_mechanism",
                            "evidence_summary",
                            "counterfactual_think",
                        ],
                    },
                    "recovery_path": {
                        "type": "object",
                        "properties": {
                            "recovery_feasibility": {"type": "string", "enum": ["recoverable", "uncertain", "unrecoverable"]},
                            "t_recovery": {"type": "integer", "description": "Must equal t_now."},
                            "recovery_rationale": {"type": "string"},
                            "recovery_think": {"type": ["string", "null"]},
                        },
                        "required": ["recovery_feasibility", "t_recovery", "recovery_rationale", "recovery_think"],
                    },
                },
                "required": ["causal_path", "recovery_path"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Image layout & request compaction helpers
# ---------------------------------------------------------------------------


def _save_jpeg_block(img: Image.Image, path: Path, quality: int = 90) -> Dict[str, Any]:
    img.save(path, format="JPEG", quality=quality)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


def _label_tile(rgb: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    w = max(110, 7 * len(text) + 12)
    draw.rectangle([0, 0, w, 20], fill=(0, 0, 0))
    draw.text((4, 3), text, fill=(255, 255, 0))
    return im


def _make_head_grid(frames: Sequence[Tuple[int, np.ndarray]], path: Path) -> Dict[str, Any]:
    """Pack up to 8 watermarked head frames into a crisp 2-row grid (max 4 cols)."""
    n = len(frames)
    cols = min(4 if n > 6 else 3, n)
    rows = (n + cols - 1) // cols
    h, w = frames[0][1].shape[:2]
    sheet = Image.new("RGB", (w * cols, h * rows), color=(15, 15, 15))
    for i, (_, rgb) in enumerate(frames):
        r, c = divmod(i, cols)
        sheet.paste(Image.fromarray(rgb), (c * w, r * h))
    return _save_jpeg_block(sheet, path)


def _make_multiview_sheet(
    step_views: Sequence[Tuple[int, Dict[str, np.ndarray]]],
    path: Path,
    t_stall: Optional[int],
    t_now: int,
) -> Dict[str, Any]:
    """Stack rows of [head | left_wrist | right_wrist] for up to 4 queried steps into 1 crisp image."""
    sample = step_views[0][1]["head"]
    h, w = sample.shape[:2]
    sheet = Image.new("RGB", (w * 3, h * len(step_views)), color=(15, 15, 15))
    for row_idx, (st, cams) in enumerate(step_views):
        tag = ""
        if t_stall is not None and st == t_stall:
            tag = " [t_stall]"
        elif st == t_now:
            tag = " [t_now]"
        tiles = [
            _label_tile(cams["head"], f"step={st}{tag} | head"),
            _label_tile(cams["left_wrist"], f"step={st} | left_wrist"),
            _label_tile(cams["right_wrist"], f"step={st} | right_wrist"),
        ]
        for col_idx, tile in enumerate(tiles):
            sheet.paste(tile, (col_idx * w, row_idx * h))
    return _save_jpeg_block(sheet, path)


def _compact_images_preserve_turn0(messages: List[Dict[str, Any]], max_images: int = MAX_IMAGES_PER_REQUEST) -> List[Dict[str, Any]]:
    """Keep Turn 0's initial images intact and drop only the oldest intermediate query images if > max_images."""
    slots = [
        (mi, bi)
        for mi, m in enumerate(messages)
        if isinstance(m.get("content"), list)
        for bi, b in enumerate(m["content"])
        if b.get("type") == "image_url"
    ]
    if len(slots) <= max_images:
        return messages
    protected = [s for s in slots if s[0] == 1]
    dynamic = [s for s in slots if s[0] != 1]
    keep_dyn = max(0, max_images - len(protected))
    to_drop = set(dynamic[: max(0, len(dynamic) - keep_dyn)])
    out = list(messages)
    for mi in sorted({i for i, _ in to_drop}):
        m = messages[mi]
        blocks = [b for bi, b in enumerate(m["content"]) if (mi, bi) not in to_drop]
        blocks.append({"type": "text", "text": "[Older query image omitted to fit image budget; step numbers remain above.]"})
        out[mi] = {**m, "content": blocks}
    return out


# ---------------------------------------------------------------------------
# Validation & summary board
# ---------------------------------------------------------------------------


def _validate_diagnosis(
    cp: Dict[str, Any],
    rp: Dict[str, Any],
    t_now: int,
    inspected_steps: set[int],
    queried_windows: List[Dict[str, Any]],
    event_steps: set[int],
) -> Dict[str, bool]:
    tc = cp.get("t_cause")
    ev = cp.get("failure_event_window")
    feas = rp.get("recovery_feasibility")
    rec_t = rp.get("t_recovery")
    rec_th = rp.get("recovery_think")

    tc_ok = type(tc) is int and 0 <= tc < t_now
    tc_grounded = tc_ok and (
        tc in inspected_steps
        or any(abs(tc - es) <= 12 for es in event_steps)
        or any(w["range"][0] <= tc <= w["range"][1] and (w["range"][1] - w["range"][0]) <= 50 for w in queried_windows)
    )
    ev_ok = (
        isinstance(ev, list)
        and len(ev) == 2
        and all(type(x) is int for x in ev)
        and 0 <= ev[0] <= ev[1] <= t_now
    )
    return {
        "t_cause_lt_t_now": tc_ok,
        "t_cause_grounded": tc_grounded,
        "event_window_valid": ev_ok,
        "causal_text_present": all(
            isinstance(cp.get(k), str) and bool(cp[k].strip())
            for k in ("failure_mechanism", "evidence_summary", "counterfactual_think")
        ),
        "t_recovery_eq_t_now": type(rec_t) is int and rec_t == t_now,
        "feasibility_valid": feas in ("recoverable", "uncertain", "unrecoverable"),
        "recovery_think_rule_ok": (
            (feas == "unrecoverable" and rec_th is None)
            or (feas in ("recoverable", "uncertain") and isinstance(rec_th, str) and bool(rec_th.strip()))
        ),
    }


def save_summary_board(
    save_path: Path,
    db: TrajectoryDatabase,
    session: Any,
    decision: Dict[str, Any],
) -> None:
    """Render 4-panel human inspection board with t_cause wrist close-up + t_now state."""
    cp = decision["causal_path"]
    rp = decision["recovery_path"]
    t_now = db.t_now
    t_cause = int(cp.get("t_cause", max(0, (db.t_stall or t_now) - 16)))
    t_cause = max(0, min(t_cause, db.max_causal_frame))
    ev = cp.get("failure_event_window") or [t_cause, min(db.max_causal_frame, t_cause + 8)]
    t_ev = max(0, min(int(ev[0]), db.max_causal_frame))
    t_pre = max(0, t_cause - 12)

    views = session.render_multiview_steps([t_pre, t_cause, t_ev, t_now])

    fig = plt.figure(figsize=(18.0, 10.5), dpi=130)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.25], hspace=0.22, wspace=0.06)

    feas = str(rp.get("recovery_feasibility", "unknown"))
    feas_color = {"recoverable": "#1e8449", "uncertain": "#d35400", "unrecoverable": "#922b21"}.get(feas, "#555555")
    fig.suptitle(
        f"[Privileged Inspector] {db.episode_name} | model={decision['model']} | "
        f"t_cause={t_cause} | event={ev} | t_stall={db.t_stall} | rec={feas.upper()} @ t_now={t_now}",
        fontsize=12.0,
        fontweight="bold",
        color=feas_color,
        y=0.985,
    )

    specs = [
        (t_pre, f"t_cause - 12\nstep={t_pre}", "#888888", 1.5),
        (t_cause, f"t_cause (TARGET)\nstep={t_cause}", "#e74c3c", 4.5),
        (t_ev, f"event_start\nstep={t_ev}", "#e67e22", 3.5),
        (t_now, f"t_now\nstep={t_now}", "#f1c40f", 4.5),
    ]
    # Row 0: head view; Row 1: right_wrist view (or left_wrist if left arm more active near t_cause)
    tl = session.timeline or {}
    l_act = float(np.sum(tl.get("arm_dL2_L", [0])[max(0, t_cause - 16) : min(t_now + 1, t_cause + 16)]))
    r_act = float(np.sum(tl.get("arm_dL2_R", [0])[max(0, t_cause - 16) : min(t_now + 1, t_cause + 16)]))
    wrist_key = "left_wrist" if l_act > r_act * 1.3 else "right_wrist"

    for col, (st, title, bcolor, lw) in enumerate(specs):
        ax0 = fig.add_subplot(gs[0, col])
        ax0.imshow(views[st]["head"])
        ax0.set_title(f"{title} (head)", fontsize=9.8, fontweight="bold" if lw >= 3.5 else "normal")
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor(bcolor)
            sp.set_linewidth(lw)

        ax1 = fig.add_subplot(gs[1, col])
        ax1.imshow(views[st][wrist_key])
        ax1.set_title(f"step={st} ({wrist_key})", fontsize=9.2)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_edgecolor(bcolor)
            sp.set_linewidth(max(1.2, lw - 1.5))

    ax_txt = fig.add_subplot(gs[2, :])
    ax_txt.axis("off")
    tok = decision["total_tokens"]
    lines = [
        f"META: queries={decision['queries_used']}/{decision['max_queries']} | "
        f"tokens={tok['prompt']}+{tok['completion']}={tok['total']} | "
        f"api_sec={decision['total_latency_sec']:.1f}s | physics_extract={decision['physics_extract_sec']:.2f}s",
        "",
        f"[TRACK 1 — CAUSAL] t_cause={cp.get('t_cause')} | event={cp.get('failure_event_window')} | mech={cp.get('failure_mechanism')}",
    ]
    lines.extend(textwrap.wrap(f"  Evidence: {cp.get('evidence_summary', '')}", width=136, subsequent_indent="    "))
    lines.extend(textwrap.wrap(f"  Counterfactual: {cp.get('counterfactual_think', '')}", width=136, subsequent_indent="    "))
    lines.append("")
    lines.append(f"[TRACK 2 — RECOVERY @ t_now={rp.get('t_recovery')}] feasibility={feas.upper()}")
    lines.extend(textwrap.wrap(f"  Rationale: {rp.get('recovery_rationale', '')}", width=136, subsequent_indent="    "))
    lines.extend(textwrap.wrap(f"  Recovery Think: {rp.get('recovery_think')}", width=136, subsequent_indent="    "))

    box = patches.FancyBboxPatch(
        (0.005, 0.02), 0.99, 0.96, boxstyle="round,pad=0.015",
        linewidth=1.5, edgecolor="#bbbbbb", facecolor="#f8f9fa", transform=ax_txt.transAxes,
    )
    ax_txt.add_patch(box)
    ax_txt.text(0.014, 0.94, "\n".join(lines), transform=ax_txt.transAxes, fontsize=9.0, va="top", ha="left", family="monospace")
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Harness
# ---------------------------------------------------------------------------


class PrivilegedCausalInspector:
    """Single-stage active-zoom inspector backed by strictly causal (`<= t_now`) privileged physics."""

    def __init__(
        self,
        api_config_path: Path,
        etude_root: Path = ETUDE_ROOT,
        model_override: Optional[str] = None,
        max_tokens: int = 16384,
        max_queries: int = DEFAULT_MAX_QUERIES,
        temperature: float = 0.0,
        max_retries: int = 6,
        api_key_slot: Optional[RUAApiKey] = None,
    ) -> None:
        with open(api_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        prov_name = cfg.get("default_provider") or next(iter(cfg["providers"].keys()))
        prov = cfg["providers"][prov_name]
        self.etude_root = Path(etude_root).resolve()
        self.base_url = str(prov["base_url"]).rstrip("/")
        self.api_key_slot = api_key_slot
        self.api_key = api_key_slot.secret if api_key_slot is not None else str(prov["api_key"])
        self.model = str(model_override or DEFAULT_MODEL)
        self.max_tokens = int(max_tokens)
        self.max_queries = int(max_queries)
        self.temperature = float(temperature)
        self.max_retries = int(max_retries)

    def _call_chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
    ) -> Tuple[Dict[str, Any], float]:
        payload = {
            "model": self.model,
            "messages": _compact_images_preserve_turn0(messages, MAX_IMAGES_PER_REQUEST),
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        endpoint = self.base_url + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            if self.api_key_slot is not None:
                self.api_key_slot.wait()
            t0 = time.perf_counter()
            try:
                with requests.post(endpoint, headers=headers, json=payload, timeout=(20, 180), stream=True) as resp:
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
                            raise RuntimeError(f"API stream error: {str(chunk['error'])[:300]}")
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
                wait = max(getattr(exc, "retry_after_s", 0.0), min(30.0, 2.5 * attempt))
                if self.api_key_slot is not None and isinstance(exc, ModelGatewayThrottled):
                    self.api_key_slot.defer(wait)
                print(f"  [API retry {attempt}/{self.max_retries}] {exc} (sleep {wait:.1f}s)", flush=True)
                time.sleep(wait)
        raise RuntimeError(f"VLM API failed after {self.max_retries} attempts: {last_err}")

    def inspect_episode(self, episode_dir: Path, out_dir: Path, task_config: str = "demo_clean") -> Dict[str, Any]:
        db = TrajectoryDatabase(episode_dir)
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        img_dir = out_dir / "inspected_images"
        if img_dir.exists():
            shutil.rmtree(img_dir)
        img_dir.mkdir(parents=True, exist_ok=True)

        session = open_causal_physics_provider(
            episode_dir=episode_dir, etude_root=self.etude_root, task_config=task_config
        )
        try:
            tl = session.extract_timeline()
            (out_dir / "physics_events.json").write_text(
                json.dumps(
                    {
                        "task_name": tl["task_name"],
                        "seed": tl["seed"],
                        "t_stall": tl["t_stall"],
                        "t_now": tl["t_now"],
                        "extract_sec": tl["extract_sec"],
                        "obj_meta": tl["obj_meta"],
                        "events": tl["events"],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (out_dir / "prompt_system.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")

            overview = db.get_initial_overview(num_coarse_frames=7)
            head_overview_block = _make_head_grid(overview["frames"], img_dir / "turn0_head_overview.jpg")
            t_now_views = session.render_multiview_steps([db.t_now])
            t_now_3cam_block = _make_multiview_sheet(
                [(db.t_now, t_now_views[db.t_now])], img_dir / "turn0_t_now_3cam.jpg", db.t_stall, db.t_now
            )

            anchor_str = (
                f"t_stall={db.t_stall}, t_now={db.t_now}"
                if db.t_stall is not None
                else f"t_stall=None, t_now={db.t_now}"
            )
            turn0_text = (
                f"## Episode Overview (Strictly Causal: step <= t_now={db.t_now} ONLY)\n"
                f"- Task: `{db.task_name}` (seed={db.seed})\n"
                f"- Instruction: \"{db.instruction}\"\n"
                f"- ProgressHead anchors: {anchor_str} (`{db.trigger_reason}`)\n\n"
                f"## ProgressHead Curve (step <= {db.t_now})\n"
                f"{overview['progress_table']}\n\n"
                f"## Discovered Objects (step=0 vs step={db.t_now})\n"
                f"{format_objects_table(tl)}\n\n"
                f"## Chronological Physical Event Timeline (step <= {db.t_now})\n"
                f"{format_event_timeline(tl)}\n\n"
                f"## Attached Initial Images\n"
                f"1. `turn0_head_overview.jpg`: coarse head-camera overview frames at steps {overview['coarse_steps']}.\n"
                f"2. `turn0_t_now_3cam.jpg`: full-resolution 3-camera strip `[head | left_wrist | right_wrist]` at `t_now={db.t_now}`.\n\n"
                f"## Budget & Task\n"
                f"You have **{self.max_queries} query attempts** (`inspect_frames` + `inspect_physics` combined; `submit_diagnosis` is separate).\n"
                f"Inspect the earliest suspicious physical anomaly (using `include_wrists=True` if the head view is occluded), "
                f"verify exact timing with `inspect_physics`, and call `submit_diagnosis`."
            )

            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": turn0_text},
                        head_overview_block,
                        t_now_3cam_block,
                    ],
                },
            ]

            inspected_steps: set[int] = set(overview["coarse_steps"]) | {db.t_now}
            event_steps: set[int] = {int(e["step"]) for e in tl["events"]} | {int(e["end_step"]) for e in tl["events"]}
            queried_windows: List[Dict[str, Any]] = []
            trace_turns: List[Dict[str, Any]] = [{"turn": 0, "role": "user_turn0", "text": turn0_text}]

            queries_used = 0
            post_budget_turns = 0
            consec_trunc = 0
            truncated_turns = 0
            total_tokens = {"prompt": 0, "completion": 0, "total": 0}
            total_latency = 0.0
            submitted_payload: Optional[Dict[str, Any]] = None
            last_attempted: Optional[Dict[str, Any]] = None

            max_loop_turns = self.max_queries + 6
            for turn_idx in range(1, max_loop_turns + 1):
                tool_choice = "required" if consec_trunc else "auto"
                resp, latency = self._call_chat_stream(messages, TOOL_SCHEMAS, tool_choice=tool_choice)
                total_latency += latency
                usage = resp.get("usage") or {}
                for k in ("prompt", "completion", "total"):
                    total_tokens[k] += int(usage.get(f"{k}_tokens", 0) or 0)

                fin = resp.get("finish_reason")
                tool_calls = resp.get("tool_calls") or []
                turn_log: Dict[str, Any] = {
                    "turn": turn_idx,
                    "latency_sec": round(latency, 3),
                    "finish_reason": fin,
                    "usage": usage,
                    "tool_calls": [],
                }

                if fin == "length":
                    truncated_turns += 1
                    consec_trunc += 1
                    nudge = (
                        f"Your previous response hit the token limit. Keep reasoning brief (2-3 sentences) and immediately "
                        f"call one tool (`inspect_frames`, `inspect_physics`, or `submit_diagnosis`; "
                        f"remaining queries: {max(0, self.max_queries - queries_used)}/{self.max_queries})."
                    )
                    messages.append({"role": "assistant", "content": "[Reasoning truncated at token limit before tool call.]"})
                    messages.append({"role": "user", "content": nudge})
                    turn_log["nudge"] = nudge
                    trace_turns.append(turn_log)
                    if consec_trunc >= 3:
                        break
                    continue

                consec_trunc = 0
                if not tool_calls:
                    if resp.get("content"):
                        messages.append({"role": "assistant", "content": resp["content"]})
                    else:
                        messages.append({"role": "assistant", "content": "[Empty response without tool call.]"})
                    if queries_used >= self.max_queries:
                        post_budget_turns += 1
                    nudge = "Call `inspect_frames`, `inspect_physics`, or `submit_diagnosis` directly."
                    messages.append({"role": "user", "content": nudge})
                    turn_log["nudge"] = nudge
                    trace_turns.append(turn_log)
                    if post_budget_turns >= 2:
                        break
                    continue

                # Ensure every tool call has an id and valid JSON args
                valid_tcs = []
                parsed_list = []
                for idx, tc in enumerate(tool_calls):
                    if not tc.get("id"):
                        tc["id"] = f"call_{turn_idx}_{idx}"
                    raw_args = (tc.get("function") or {}).get("arguments")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if not isinstance(args, dict):
                            raise ValueError("args must be JSON object")
                        parsed_list.append((tc, args, True))
                        valid_tcs.append(tc)
                    except Exception as exc:
                        parsed_list.append((tc, {"_error": str(exc)}, False))

                if valid_tcs:
                    messages.append({"role": "assistant", "content": resp.get("content"), "tool_calls": valid_tcs})
                else:
                    messages.append({"role": "assistant", "content": resp.get("content") or "[Malformed tool arguments.]"})
                    messages.append({"role": "user", "content": "Your tool call arguments were invalid JSON. Retry cleanly."})
                    trace_turns.append(turn_log)
                    continue

                new_image_blocks: List[Dict[str, Any]] = []
                hit_budget = False

                for tc, args, ok_json in parsed_list:
                    if not ok_json:
                        continue
                    tc_id = tc["id"]
                    fn = (tc.get("function") or {}).get("name", "")
                    tc_entry: Dict[str, Any] = {"name": fn, "args": args}

                    if fn == "submit_diagnosis":
                        cp = args.get("causal_path") if isinstance(args.get("causal_path"), dict) else {}
                        rp = args.get("recovery_path") if isinstance(args.get("recovery_path"), dict) else {}
                        if rp and "t_recovery" not in rp:
                            rp = {**rp, "t_recovery": db.t_now}
                        last_attempted = {"causal_path": cp, "recovery_path": rp}
                        checks = _validate_diagnosis(cp, rp, db.t_now, inspected_steps, queried_windows, event_steps)
                        failed = [k for k, v in checks.items() if not v]
                        if failed:
                            msg = f"Diagnosis rejected. Failed checks: {failed}. Fix those fields and call `submit_diagnosis` again."
                            tc_entry["status"] = "validation_failed"
                            tc_entry["failed_checks"] = failed
                        else:
                            msg = "Diagnosis accepted."
                            tc_entry["status"] = "accepted"
                            submitted_payload = last_attempted
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                        turn_log["tool_calls"].append(tc_entry)
                        continue

                    if fn in ("inspect_frames", "inspect_physics"):
                        if queries_used >= self.max_queries:
                            hit_budget = True
                            msg = f"Query budget exhausted (0/{self.max_queries}). Call `submit_diagnosis` now."
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                            tc_entry["status"] = "over_budget"
                            turn_log["tool_calls"].append(tc_entry)
                            continue

                        queries_used += 1
                        rem = self.max_queries - queries_used
                        try:
                            q_s = int(args.get("start_step", 0))
                            q_e = int(args.get("end_step", db.t_now))
                        except Exception as exc:
                            msg = f"Invalid integer step arguments: {exc}. Remaining queries: {rem}/{self.max_queries}."
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                            tc_entry["status"] = "invalid_args"
                            turn_log["tool_calls"].append(tc_entry)
                            continue

                        if fn == "inspect_frames":
                            include_wrists = bool(args.get("include_wrists", False))
                            max_n = 4 if include_wrists else 6
                            n_req = max(1, min(max_n, int(args.get("num_frames", max_n))))
                            s_clamped = max(0, min(q_s, db.max_causal_frame))
                            e_clamped = max(s_clamped, min(q_e, db.max_causal_frame))
                            steps = sorted(
                                set(np.linspace(s_clamped, e_clamped, min(n_req, e_clamped - s_clamped + 1)).round().astype(int).tolist())
                            )
                            inspected_steps.update(steps)
                            queried_windows.append(
                                {"turn": turn_idx, "tool": "inspect_frames", "range": [s_clamped, e_clamped], "steps": steps, "wrists": include_wrists}
                            )
                            if include_wrists:
                                mv = session.render_multiview_steps(steps)
                                sheet_name = f"turn{turn_idx}_q{queries_used:02d}_3cam.jpg"
                                blk = _make_multiview_sheet([(st, mv[st]) for st in steps], img_dir / sheet_name, db.t_stall, db.t_now)
                                desc = f"Query {queries_used} [head | left_wrist | right_wrist] rows for steps={steps}."
                            else:
                                raw = db._decode_frames_causal(steps)
                                wm = [(st, render_step_watermark(raw[st], st, db.t_stall, db.max_causal_frame)) for st in steps]
                                sheet_name = f"turn{turn_idx}_q{queries_used:02d}_head.jpg"
                                blk = _make_head_grid(wm, img_dir / sheet_name)
                                desc = f"Query {queries_used} head-camera frames for steps={steps}."
                            new_image_blocks.append({"type": "text", "text": desc})
                            new_image_blocks.append(blk)
                            msg = f"{desc} See attached image. Remaining queries: {rem}/{self.max_queries}."
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                            tc_entry.update({"status": "ok", "steps": steps, "include_wrists": include_wrists, "sheet": sheet_name})
                        else:
                            stride = max(1, int(args.get("stride", 1)))
                            res = format_physics_window_table(tl, q_s, q_e, stride=stride)
                            queried_windows.append(
                                {"turn": turn_idx, "tool": "inspect_physics", "range": res["effective_range"], "stride": res["effective_stride"]}
                            )
                            notes_str = (" ".join(res["clamped_notes"]) + "\n") if res["clamped_notes"] else ""
                            msg = (
                                f"{notes_str}Physics telemetry for steps {res['effective_range']} (stride={res['effective_stride']}):\n"
                                f"{res['table_text']}\n\nRemaining queries: {rem}/{self.max_queries}."
                            )
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": msg})
                            tc_entry.update({"status": "ok", "effective_range": res["effective_range"], "stride": res["effective_stride"]})
                        turn_log["tool_calls"].append(tc_entry)
                    else:
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": f"Unknown tool `{fn}`."})
                        tc_entry["status"] = "unknown_tool"
                        turn_log["tool_calls"].append(tc_entry)

                if new_image_blocks:
                    messages.append(
                        {"role": "user", "content": [{"type": "text", "text": "Images from your frame query:"}, *new_image_blocks]}
                    )
                trace_turns.append(turn_log)
                if submitted_payload is not None:
                    break
                if hit_budget:
                    post_budget_turns += 1
                    if post_budget_turns >= 2:
                        break

            final_payload = submitted_payload or last_attempted or {"causal_path": {}, "recovery_path": {}}
            cp = final_payload.get("causal_path") or {}
            rp = final_payload.get("recovery_path") or {}
            checks = _validate_diagnosis(cp, rp, db.t_now, inspected_steps, queried_windows, event_steps)
            state_summary = db.extract_generic_state_summary()

            decision = {
                "episode_name": db.episode_name,
                "task_name": db.task_name,
                "seed": db.seed,
                "model": self.model,
                "protocol": "privileged_physics_multiview_single_stage",
                "physics_source": tl.get("source_mode", "unknown"),
                "t_stall": db.t_stall,
                "t_now": db.t_now,
                "trigger_reason": db.trigger_reason,
                "queries_used": queries_used,
                "max_queries": self.max_queries,
                "truncated_turns": truncated_turns,
                "queried_windows": queried_windows,
                "causal_path": cp,
                "recovery_path": rp,
                "generic_state_summary": state_summary,
                "total_tokens": total_tokens,
                "total_latency_sec": round(total_latency, 3),
                "physics_extract_sec": tl["extract_sec"],
                "_validation": {"submitted": last_attempted is not None, **checks, "all_valid": submitted_payload is not None and all(checks.values())},
            }
            (out_dir / "parsed_decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
            (out_dir / "conversation_trace.json").write_text(
                json.dumps({"episode_name": db.episode_name, "turns": trace_turns}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            with _PLOT_LOCK:
                save_summary_board(out_dir / "inspector_summary.png", db, session, decision)
            return decision
        finally:
            session.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Option A: Privileged Physics + Multi-View Single-Stage Causal Inspector")
    parser.add_argument("--etude-root", type=Path, default=ETUDE_ROOT)
    parser.add_argument(
        "--rollout-dir",
        nargs="+",
        type=Path,
        default=None,
        help="One or more rollout directories containing summary.json (auto-selects FAIL episodes)",
    )
    parser.add_argument("--episode-dirs", nargs="+", type=Path, default=None, help="Explicit failed episode directories")
    parser.add_argument("--episodes", nargs="+", type=str, default=None, help="Optional episode name filter when using --rollout-dir")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-queries", type=int, default=DEFAULT_MAX_QUERIES)
    parser.add_argument("--task-config", type=str, default="demo_clean")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--api-keys", type=Path, default=None)
    args = parser.parse_args()

    ep_dirs: List[Path] = []
    if args.episode_dirs:
        ep_dirs = [p.resolve() for p in args.episode_dirs]
    elif args.rollout_dir is not None:
        for raw_rdir in args.rollout_dir:
            rdir = raw_rdir.resolve()
            summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            for ep in summary["episodes"]:
                if not ep["success"]:
                    name = Path(ep["paths"]["episode_dir"]).name
                    if args.episodes is None or name in args.episodes:
                        ep_dirs.append(rdir / name)
    else:
        parser.error("Provide either --episode-dirs or --rollout-dir")

    out_root = args.output_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    keys = load_rua_api_keys(args.api_keys) if args.api_keys else ()
    api_cfg = args.etude_root.resolve() / "configs" / "api.yaml"
    queue = RUAJobQueue(
        [(i, "inspector", {"episode_name": ep_dir.name}) for i, ep_dir in enumerate(ep_dirs)],
        keys,
        out_root / "api_dispatch.jsonl",
    )
    num_workers = max(1, min(int(args.workers), len(ep_dirs))) if ep_dirs else 1

    def _run_one() -> Tuple[int, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        (idx, _, _), key = queue.take()
        ep_dir = ep_dirs[idx]
        print(f"\n[{idx + 1}/{len(ep_dirs)}] Inspecting {ep_dir.name} (model={args.model})...", flush=True)
        inspector = PrivilegedCausalInspector(
            api_config_path=api_cfg,
            etude_root=args.etude_root,
            model_override=args.model,
            max_tokens=args.max_tokens,
            max_queries=args.max_queries,
            api_key_slot=key,
        )
        try:
            rec = inspector.inspect_episode(ep_dir, out_root / ep_dir.name, task_config=args.task_config)
            return idx, rec, None
        except Exception as exc:
            detail = key.redact(str(exc)) if key is not None else str(exc)
            return idx, None, {"episode_name": ep_dir.name, "error_type": type(exc).__name__, "error": detail}

    finished: Dict[int, Dict[str, Any]] = {}
    errors: Dict[int, Dict[str, Any]] = {}
    if ep_dirs:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futs = [pool.submit(_run_one) for _ in ep_dirs]
            for fut in as_completed(futs):
                idx, rec, err = fut.result()
                if err is not None:
                    errors[idx] = err
                    print(f"  ERROR [{err['episode_name']}]: {err['error']}", flush=True)
                else:
                    finished[idx] = rec
                    cp, rp, tok = rec["causal_path"], rec["recovery_path"], rec["total_tokens"]
                    print(
                        f"  DONE [{rec['episode_name']}] ({rec.get('physics_source')}) | q={rec['queries_used']}/{rec['max_queries']} | "
                        f"t_cause={cp.get('t_cause')} win={cp.get('failure_event_window')} mech={cp.get('failure_mechanism')} | "
                        f"rec={rp.get('recovery_feasibility')}@{rp.get('t_recovery')} | "
                        f"tok={tok['total']} | api={rec['total_latency_sec']:.1f}s | phys={rec['physics_extract_sec']:.2f}s | "
                        f"valid={rec['_validation']['all_valid']}",
                        flush=True,
                    )

    results = [finished[i] for i in sorted(finished)]
    err_list = [errors[i] for i in sorted(errors)]
    summary = {
        "model": args.model,
        "protocol": "privileged_physics_multiview_single_stage",
        "num_requested": len(ep_dirs),
        "num_inspected": len(results),
        "num_valid": sum(1 for r in results if r["_validation"]["all_valid"]),
        "recovery_counts": {
            k: sum(1 for r in results if (r.get("recovery_path") or {}).get("recovery_feasibility") == k)
            for k in ("recoverable", "uncertain", "unrecoverable")
        },
        "episodes": results,
        "errors": err_list,
    }
    (out_root / "inspector_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PrivilegedInspector] Done: {summary['num_valid']}/{summary['num_requested']} valid -> {out_root / 'inspector_summary.json'}")
    return int(bool(err_list))


if __name__ == "__main__":
    raise SystemExit(main())
