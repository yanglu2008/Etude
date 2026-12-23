"""Video-first dual-track causal Inspector (strictly <= t_now)."""

from __future__ import annotations

import argparse
import base64
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import re
import shutil
import subprocess
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import requests
import yaml
from imageio_ffmpeg import get_ffmpeg_exe

from etude.serving.rua_api import RUAApiKey, RUAJobQueue, load_rua_api_keys
from etude.serving.vlm_http import ModelGatewayThrottled, check_model_response
from PIL import Image

from .trajectory_db import TrajectoryDatabase, render_step_watermark

ETUDE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "glm-5.3-flash"
DEFAULT_VISUAL_REASONING_EFFORT = "medium"
DEFAULT_MAX_QUERIES = 20
MAX_FRAME_SHEETS = 6
FRAMES_PER_CHUNK = 8
MAX_VISUAL_REVIEW_TURNS = 3
VISUAL_RETRY_TOKENS = 16384
VIDEO_PROTOCOL = "native_openai_tools_video_stream"
_PLOT_LOCK = threading.Lock()


VISUAL_SYSTEM_PROMPT = """Use only the video and timeline sheets. Submit `submit_visual_review` with a brief observation for each sheet in the requested order and one preliminary visual hypothesis. Two or three factual sentences per sheet are enough. Cite step ranges, finger position, object motion relative to the fingers or fixed scene, and visible support. Include smaller visible changes before the final outcome. Group unchanged spans and flag occlusion instead of speculating. In the hypothesis give the earliest visible change, or state that its timing is unclear. Save causal analysis for the next stage."""


VISUAL_REVIEW_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "submit_visual_review",
            "description": "Submit the completed visual observations for all timeline sheets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "window_reviews": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "window": {"type": "string", "description": "Exact ID of the supplied timeline sheet."},
                                "assessment": {"type": "string", "description": "Chronological observations by step range: end effector, object, relative drift or rotation, visible contact/support, and uncertainty."},
                            },
                            "required": ["window", "assessment"],
                        },
                    },
                    "visual_hypothesis": {"type": "string", "description": "Earliest visible departure from task progress, its step range, and uncertainty."},
                },
                "required": ["window_reviews", "visual_hypothesis"],
            },
        },
    },
]


SYSTEM_PROMPT = """You are an expert robotic manipulation failure analyst inspecting a FAILED tabletop manipulation episode of a bimanual robot using a strictly causal read-only trajectory database (`step <= t_now` ONLY; future frames and actions after `t_now` do not exist).

## Rollout termination
The collector ends a rollout immediately when the simulator reports task success. This rollout was recorded as a failure, so the observed prefix contains no simulator-confirmed task completion. Partial progress and completed intermediate steps are possible. An object appearing near the goal, staying still briefly, or receiving a high ProgressHead score does not establish task success. If the footage gives the impression that the entire task was completed and later undone, recheck the physical evidence and describe what remained incomplete or uncertain.

## Your Available Tools & Strict Query Budget
The initial user message gives the shared query budget for `inspect_frames` and `inspect_actions`.
- Each query reports the remaining attempts.
- `submit_diagnosis` does not use the query budget. Submit once you have evidence for the timeline and both judgments.
- The first submission must include both tracks. If the tool asks for a revision, submit only the fields that need to change under their original paths. Previously supplied fields are retained.
- All queries are hard-clamped to `step <= t_now`.

## Mandatory Investigation Workflow
1. Understand the goal from `instruction` and watch the entire attached head-camera video from step 0 through `t_now` to establish the order of actions and visible changes. The on-screen `step` is the original trajectory index. Reconstruct the timeline through `t_stall` using the video, ProgressHead curve, gripper transitions, and targeted queries. If there is no `t_stall`, reconstruct the timeline through `t_now`.
2. **Verify the saved visual review.** Start with the visual observations submitted before action data was available. Compare any earlier relative shift or loss of support with the final visible failure. Use action data to check timing and explain a discrepancy with new observations if you revise the visual hypothesis.
   - If two sampled frames bracket a possible change, query those intermediate frames and the corresponding actions. Action `s` applies between observations `s` and `s+1`. Gripper commands do not measure actual finger separation, applied force, contact, or whether an object stays held. Use visible object motion to judge the outcome when the command and result differ. Overlap in the image does not establish a grasp or support. A quiet frame near a fixture does not establish successful placement. Look for the intended physical relation and whether it persists as the end effector moves clear; state uncertainty when that evidence is missing.
3. **Find the first physical departure from task progress.** Before blaming a later release, impact, or failed retry, verify that the relevant goal condition or preceding task stage actually held before it. If the object is already displaced or misaligned, inspect backward to find when its state first changed. Describe that transition between a directly inspected before frame and after frame. Distinguish the visible change from its inferred mechanism, and explain what earlier change you checked. Then choose `t_cause` on or before the before frame, where a preventive intervention could address this transition. Use a concise generic `snake_case` failure mechanism grounded in the evidence, such as `premature_gripper_release`, `slip_while_gripper_closed`, `collision_or_knock_over`, `missed_grasp`, `misaligned_placement`, or `workspace_obstruction`.
4. Review `t_stall` through `t_now`: describe what the robot attempted, what changed or stayed the same, and what observable evidence explains the lack of progress. Use targeted frame or action queries if the interval is unclear from the initial overview. Treat `t_stall` as a ProgressHead estimate of stall onset. Check both sides of it when locating the causal event, and revise `t_cause` if the later evidence changes the diagnosis. State any uncertainty about why progress stalled. If no stall onset was recorded, state that in the interval summary.
5. Judge in-place recovery from the observed state at `t_now`, then submit both tracks.

## Dual-Track Decoupled Output Schema (via `submit_diagnosis`)
You MUST produce BOTH independent tracks cleanly—NEVER conflate "whether a drop or mistake occurred earlier" with "whether the `t_now` scene itself can be recovered in-place":

1. **Track 1 — `causal_path` (MANDATORY for every failed episode)**:
   - `pre_stall_summary`: Short chronological account of step 0 through `t_stall` (or `t_now` when there is no stall onset), with step references for the main actions and visible outcomes.
   - `transition_evidence`: Give `before_step` and `after_step` from directly inspected frames, `before_state` and `after_state` describing the visible object and its relation to the end effector or support, and `earlier_check` naming an earlier candidate or interval you examined and what it showed. State any uncertainty about contact or task completion.
   - `t_cause`: exact intervention step on or before `before_step`, while a preventive correction could still address the first supported disruption.
   - `failure_event_window`: `[event_start, event_end]` (integers `<= t_now`) bracketing the visible failure event (detachment, drop, collision, missed grasp, misalignment, etc.).
   - `failure_mechanism`: concise generic `snake_case` evidence-grounded label.
   - `evidence_summary`: 2–3 restrained, factual sentences citing exact inspected `step=...` frames and exact `L_grip`/`R_grip` or arm displacement values.
   - `stall_interval_summary`: Short chronological account of `t_stall` through `t_now`, with step references and the observed reason progress stalled. If the reason is unclear, say what is missing. If there is no `t_stall`, state that no stall onset was recorded.
   - `counterfactual_think`: concise, restrained physical reflection grounded strictly in observed frames and actions: (1) current visual/contact state at `t_cause`, (2) counterfactual physical consequence if continuing unchanged, and (3) preventive corrective action to execute at `t_cause`.

2. **Track 2 — `recovery_path` (DECOUPLED in-place assessment ONLY of the `t_now` frame)**:
   - Judge ONLY the physical geometry and kinematics visible AT `t_now` (ignoring whether a failure or drop happened earlier):
     - `"recoverable"`: At `t_now`, the target object(s) remain inside the reachable open workspace in a normal, stable pose with clear approach space and no severe obstruction, so an expert planner can directly take over and complete the task in-place.
     - `"uncertain"`: At `t_now`, the target object(s) still remain on or against the tabletop, including cases with tipping/abnormal orientation, inverted/upside-down poses, noticeable displacement, proximity to or contact with the far table border, partial cropping at the camera image edge, partial occlusion, or tight proximity/wedging next to fixtures/obstacles, so whether in-place recovery succeeds requires downstream privileged planner verification.
     - `"unrecoverable"`: At `t_now`, the target object(s) have physically fallen OFF the table, are completely absent from the tabletop, or are irreversibly trapped inside a closed fixture with zero possible gripper clearance (downstream planner skips in-place recovery). Do NOT label an object merely tipped, inverted, partially cropped, or resting near the far table edge as `"unrecoverable"` — use `"uncertain"` instead.
   - The Inspector records the recovery start at `t_now` automatically.
   - `recovery_rationale`: 1–2 restrained sentences describing ONLY what is visually observable at `t_now` (no speculation). If an object is small, cylindrical, partially cropped, or visually ambiguous in pose, state `"orientation uncertain"` rather than guessing `"upright"` or `"tipped"`.
   - `recovery_think`: If `recovery_feasibility` is `"recoverable"` or `"uncertain"`, output a concise in-place recovery diagnosis and action direction grounded in `t_now` (do not assume or suggest camera repositioning); if `"unrecoverable"`, output `null`."""


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_frames",
            "description": "Fetch up to 6 evenly spaced watermarked head-camera frames within [start_step, end_step] (hard-clamped to <= t_now). Consumes one query attempt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_step": {"type": "integer", "description": "Inclusive start step (>= 0, <= t_now)."},
                    "end_step": {"type": "integer", "description": "Inclusive end step (>= start_step, <= t_now)."},
                    "num_frames": {
                        "type": "integer",
                        "description": "Number of evenly spaced frames to return (1 to 6).",
                        "minimum": 1,
                        "maximum": 6,
                    },
                },
                "required": ["start_step", "end_step", "num_frames"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_actions",
            "description": "Fetch step-by-step left/right gripper command values (0=closed, 1=open) and arm joint step-displacement L2 norms within [start_step, end_step] (hard-clamped to <= t_now). Consumes one query attempt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_step": {"type": "integer", "description": "Inclusive start step (>= 0, < t_now)."},
                    "end_step": {"type": "integer", "description": "Inclusive end step (>= start_step, <= t_now)."},
                    "stride": {
                        "type": "integer",
                        "description": "Step stride between rows (default 1 for fine-grained zoom).",
                        "minimum": 1,
                    },
                },
                "required": ["start_step", "end_step"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_diagnosis",
            "description": "Submit the final dual-track diagnosis and terminate inspection. Does not consume a query attempt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "causal_path": {
                        "type": "object",
                        "properties": {
                            "pre_stall_summary": {
                                "type": "string",
                                "description": "Chronological summary from step 0 through t_stall, or t_now if no stall onset was recorded.",
                            },
                            "transition_evidence": {
                                "type": "object",
                                "properties": {
                                    "before_step": {"type": "integer", "description": "Directly inspected frame before the first supported physical disruption."},
                                    "before_state": {"type": "string", "description": "Visible object pose, end effector or support relationship, and uncertainty before the transition."},
                                    "after_step": {"type": "integer", "description": "Directly inspected frame showing the physical change."},
                                    "after_state": {"type": "string", "description": "Visible state change and what is known about contact or support afterward."},
                                    "earlier_check": {"type": "string", "description": "An earlier step or interval examined and what it showed about onset."},
                                },
                                "required": ["before_step", "before_state", "after_step", "after_state", "earlier_check"],
                            },
                            "t_cause": {"type": "integer", "description": "Exact controllable intervention step at or before transition_evidence.before_step."},
                            "failure_event_window": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "minItems": 2,
                                "maxItems": 2,
                                "description": "[event_start, event_end] bracketing visible failure event (<= t_now).",
                            },
                            "failure_mechanism": {"type": "string"},
                            "evidence_summary": {"type": "string"},
                            "stall_interval_summary": {
                                "type": "string",
                                "description": "What happened from t_stall through t_now and what explains the lack of progress. State uncertainty or absence of a stall onset when applicable.",
                            },
                            "counterfactual_think": {"type": "string"},
                        },
                        "required": [
                            "pre_stall_summary",
                            "transition_evidence",
                            "t_cause",
                            "failure_event_window",
                            "failure_mechanism",
                            "evidence_summary",
                            "stall_interval_summary",
                            "counterfactual_think",
                        ],
                    },
                    "recovery_path": {
                        "type": "object",
                        "properties": {
                            "recovery_feasibility": {
                                "type": "string",
                                "enum": ["recoverable", "uncertain", "unrecoverable"],
                            },
                            "recovery_rationale": {"type": "string"},
                            "recovery_think": {"type": ["string", "null"]},
                        },
                        "required": [
                            "recovery_feasibility",
                            "recovery_rationale",
                            "recovery_think",
                        ],
                    },
                },
                "required": ["causal_path", "recovery_path"],
            },
        },
    },
]

REVISION_TOOL_SCHEMAS = deepcopy(TOOL_SCHEMAS)
_revision_parameters = REVISION_TOOL_SCHEMAS[-1]["function"]["parameters"]
_revision_parameters.pop("required")
for _track_schema in _revision_parameters["properties"].values():
    _track_schema.pop("required")
_revision_parameters["properties"]["causal_path"]["properties"]["transition_evidence"].pop("required")
REVISION_TOOL_SCHEMAS[-1]["function"]["description"] = (
    "Revise the previous diagnosis. Submit only the fields to change. Omitted fields are retained. "
    "A valid diagnosis ends inspection. Does not consume a query attempt."
)


def _save_frame_sheet(frames: Sequence[Tuple[int, np.ndarray]], path: Path) -> Dict[str, Any]:
    """Pack labeled frames into one image, in chronological order."""
    height, width = frames[0][1].shape[:2]
    columns = min(4 if len(frames) > 9 else 3, len(frames))
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (width * columns, height * rows))
    for index, (_, rgb) in enumerate(frames):
        row, column = divmod(index, columns)
        sheet.paste(Image.fromarray(rgb), (column * width, row * height))
    sheet.save(path, format="JPEG", quality=88)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


def _video_request_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the initial video and timeline sheets, plus the latest query sheets."""
    sheet_slots = [
        (i, j)
        for i, message in enumerate(messages)
        if isinstance(message.get("content"), list)
        for j, block in enumerate(message["content"])
        if block["type"] == "image_url"
    ]
    fixed = [(i, j) for i, j in sheet_slots if i == 1]
    recent = [(i, j) for i, j in sheet_slots if i != 1]
    query_capacity = MAX_FRAME_SHEETS - len(fixed)
    omitted = set(recent[:max(0, len(recent) - query_capacity)])
    request = list(messages)
    for index in sorted({i for i, _ in omitted}):
        message = messages[index]
        blocks = [block for j, block in enumerate(message["content"]) if (index, j) not in omitted]
        blocks.append({"type": "text", "text": "Older frame sheets omitted. Exact queried step indices remain in the tool results."})
        request[index] = {**message, "content": blocks}
    return request


def _initial_timeline_sheets(db: TrajectoryDatabase, img_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Sample the overview and two chunk windows using trajectory time alone."""
    end = db.max_causal_frame
    stall = min(db.t_stall, end) if db.t_stall is not None else None
    boundaries = sorted({0, end, *(int(s) for s in db._trace["chunk_steps"] if 0 <= int(s) <= end)})
    if stall is None:
        overview = np.linspace(0, end, 9).round().astype(int).tolist()
        anchor = max(0, len(boundaries) - 2)
    else:
        overview = np.linspace(0, stall, 7).round().astype(int).tolist()
        overview += np.linspace(stall, end, 3).round().astype(int).tolist()[1:]
        anchor = bisect_right(boundaries, stall) - 1

    def chunk_samples(offset_start: int, offset_end: int) -> List[int]:
        first = max(0, anchor + offset_start)
        last = min(len(boundaries) - 1, max(0, anchor + offset_end))
        return sorted({
            start + (stop - start) * i // FRAMES_PER_CHUNK
            for start, stop in zip(boundaries[first:last], boundaries[first + 1:last + 1])
            for i in range(FRAMES_PER_CHUNK)
        })

    groups = [
        ("overview", sorted(set(overview))),
        ("earlier_chunks", chunk_samples(-3, -1)),
        ("around_anchor", chunk_samples(-1, 1)),
    ]
    rgb_by_step = db._decode_frames_causal(sorted({step for _, steps in groups for step in steps}))
    sheets: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []
    for name, steps in groups:
        if not steps:
            continue
        frames = [(s, render_step_watermark(rgb_by_step[s], s, db.t_stall, db.t_now)) for s in steps]
        sheet = f"turn0_{name}.jpg"
        sheets.append({"window": name, "anchor_step": boundaries[anchor], "frames": steps, "sheet": sheet})
        blocks.extend([
            {"type": "text", "text": f"{name}: steps={steps}. Read left to right, then top to bottom."},
            _save_frame_sheet(frames, img_dir / sheet),
        ])
    return sheets, blocks


def _make_overview_video(db: TrajectoryDatabase, path: Path) -> Dict[str, Any]:
    """Encode the causal prefix with one labeled video frame per recorded step."""
    end_step = db.max_causal_frame
    frame_count = end_step + 1
    watermark = "drawtext=text=step=%{n}:x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.8:boxborderw=4"
    subprocess.run(
        [
            get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", str(db.video_path), "-map", "0:v:0", "-an", "-sn", "-dn",
            "-frames:v", str(frame_count), "-vf", watermark, "-fps_mode", "passthrough",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ],
        check=True,
    )
    cap = cv2.VideoCapture(str(path))
    try:
        actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or actual_frames != frame_count:
            raise RuntimeError(f"Causal video frame count mismatch: expected {frame_count}, got {actual_frames}.")
    finally:
        cap.release()
    return {
        "file": path.name,
        "start_step": 0,
        "end_step": end_step,
        "frame_count": frame_count,
        "bytes": path.stat().st_size,
    }


def _build_turn0_message(
    overview: Dict[str, Any], max_queries: int, clip_end: Optional[int],
    visual_review: Dict[str, Any], media_blocks: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Add telemetry and the frozen visual review in the diagnosis phase."""
    t_stall = overview["t_stall"]
    anchor_str = (
        f"**`t_stall={t_stall}`**, **`t_now={overview['t_now']}`**"
        if t_stall is not None
        else f"**`t_stall=None` (no alarm)**, **`t_now={overview['t_now']}`**"
    )
    if clip_end is None:
        media_description = (
            "## Timeline Frame Sheets\n"
            "The four sheets cover the causal prefix in order. Each image contains labeled samples from its interval. "
            "Use targeted frame queries to verify changes between those samples.\n\n"
        )
    else:
        media_description = (
            "## Head-Camera Video\n"
            f"The attached MP4 contains every recorded frame from step 0 through step {clip_end} inclusive. "
            "Use the watermarked step indices and inspect exact frames and commands to verify the critical event.\n\n"
        )
    text = (
        f"## Episode Overview (Strictly Causal: step <= t_now={overview['t_now']} ONLY)\n"
        f"- Task: `{overview['task_name']}` (seed={overview['seed']})\n"
        f"- Instruction: \"{overview['instruction']}\"\n"
        f"- ProgressHead anchors: {anchor_str} (`{overview['trigger_reason']}`)\n\n"
        f"## ProgressHead Curve (truncated at step <= {overview['t_now']})\n"
        f"{overview['progress_table']}\n\n"
        f"## Gripper Open/Close Transition Summary (step < {overview['t_now']})\n"
        f"{overview['gripper_summary']}\n\n"
        f"{media_description}"
        f"## Previously Submitted Visual Review\n{json.dumps(visual_review, indent=2, ensure_ascii=False)}\n\n"
        "The visual review was recorded before action data was available. Preserve it as the record of that phase. "
        "If a command and the visible outcome differ, distinguish the command from the observed motion or support.\n\n"
        f"## Budget & Task\n"
        f"You have **{max_queries} query attempts** remaining (`{max_queries}/{max_queries}`, shared across `inspect_frames` and `inspect_actions`; "
        f"`submit_diagnosis` is separate and does not use your budget).\n"
        "Use `inspect_frames` and `inspect_actions` to check the timeline and zoom into candidate causal events. "
        "Submit the timeline summaries and causal evidence in `causal_path`, and the current-state assessment in `recovery_path`."
    )
    return [{"type": "text", "text": text}, *media_blocks], text


def _format_objects_compact(state_summary: Dict[str, Any], max_items: int = 4) -> str:
    objs = state_summary.get("objects") or {}
    if not objs:
        return "none"
    ranked = sorted(objs.items(), key=lambda kv: float(kv[1].get("delta_xyz_norm", 0.0)), reverse=True)
    parts = [
        f"{name}(dxyz={info.get('delta_xyz_norm', 0.0):.3f}m, up_z={info.get('up_z_at_t_now', 0.0):.3f})"
        for name, info in ranked[:max_items]
    ]
    return "; ".join(parts)


def save_inspector_summary_board(
    save_path: Path,
    db: TrajectoryDatabase,
    model_name: str,
    decision: Dict[str, Any],
    state_summary: Dict[str, Any],
    queries_used: int,
    max_queries: int,
    total_tokens: Dict[str, int],
    total_latency_sec: float,
) -> None:
    """Render clean 4-panel human inspection board: [t_cause-16, t_cause(RED), event_start(ORANGE), t_now(YELLOW)]."""
    cp = decision.get("causal_path") or {}
    rp = decision.get("recovery_path") or {}

    t_now = db.t_now
    t_now_frame = db.max_causal_frame
    fallback_anchor = db.t_stall if db.t_stall is not None else t_now_frame
    t_cause_raw = cp.get("t_cause")
    t_cause = int(t_cause_raw) if isinstance(t_cause_raw, (int, float)) else max(0, fallback_anchor - 16)
    t_cause = max(0, min(t_cause, t_now_frame))
    t_pre = max(0, t_cause - 16)

    ev_win = cp.get("failure_event_window")
    if isinstance(ev_win, list) and len(ev_win) >= 1 and isinstance(ev_win[0], (int, float)):
        t_ev = max(0, min(int(ev_win[0]), t_now_frame))
    else:
        t_ev = min(t_now_frame, t_cause + 16)

    panel_specs = [
        (t_pre, f"t_cause - 16\nstep={t_pre}", "#999999", 1.5),
        (t_cause, f"t_cause (TARGET)\nstep={t_cause}", "#e74c3c", 5.0),
        (t_ev, f"event_start\nstep={t_ev}", "#e67e22", 3.5),
        (t_now_frame, f"t_now\nstep={t_now}", "#f1c40f", 5.0),
    ]
    frames = db._decode_frames_causal([s for s, _, _, _ in panel_specs])

    fig = plt.figure(figsize=(18.0, 8.6), dpi=130)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.35], hspace=0.22, wspace=0.08)

    feas = str(rp.get("recovery_feasibility", "unknown"))
    feas_color = {"recoverable": "#1e8449", "uncertain": "#d35400", "unrecoverable": "#922b21"}.get(feas, "#555555")
    t_stall_str = str(db.t_stall) if db.t_stall is not None else "None"

    fig.suptitle(
        f"{db.episode_name} | seed={db.seed} | model={model_name} | "
        f"t_cause={t_cause} | t_stall={t_stall_str} | recovery={feas.upper()} @ t_now={t_now}",
        fontsize=12.5,
        fontweight="bold",
        color=feas_color,
        y=0.98,
    )

    for col, (st, title, border_hex, lw) in enumerate(panel_specs):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(frames[st])
        ax.set_title(title, fontsize=10.5, fontweight="bold" if lw >= 3.5 else "normal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(border_hex)
            spine.set_linewidth(lw)

    ax_txt = fig.add_subplot(gs[1, :])
    ax_txt.axis("off")

    wrap_w = 132
    obj_str = _format_objects_compact(state_summary)
    lines: List[str] = [
        f"META: queries={queries_used}/{max_queries} | tokens={total_tokens.get('prompt',0)}+{total_tokens.get('completion',0)}={total_tokens.get('total',0)} | "
        f"latency={total_latency_sec:.1f}s | t_stall={t_stall_str} | objects@t_now: {obj_str}",
        "",
        f"[TRACK 1 — CAUSAL PATH]  t_cause={cp.get('t_cause')} | event_window={cp.get('failure_event_window')} | mechanism={cp.get('failure_mechanism')}",
    ]
    lines.extend(textwrap.wrap(f"  Evidence: {cp.get('evidence_summary', '')}", width=wrap_w, subsequent_indent="    "))
    lines.extend(textwrap.wrap(f"  Counterfactual Think: {cp.get('counterfactual_think', '')}", width=wrap_w, subsequent_indent="    "))
    lines.append("")
    lines.append(
        f"[TRACK 2 — RECOVERY PATH @ t_now={rp.get('t_recovery')}]  feasibility={feas.upper()}"
    )
    lines.extend(textwrap.wrap(f"  Rationale: {rp.get('recovery_rationale', '')}", width=wrap_w, subsequent_indent="    "))
    lines.extend(textwrap.wrap(f"  Recovery Think: {rp.get('recovery_think')}", width=wrap_w, subsequent_indent="    "))

    box = patches.FancyBboxPatch(
        (0.005, 0.02),
        0.99,
        0.96,
        boxstyle="round,pad=0.015",
        linewidth=1.5,
        edgecolor="#bbbbbb",
        facecolor="#f8f9fa",
        transform=ax_txt.transAxes,
    )
    ax_txt.add_patch(box)
    ax_txt.text(
        0.016,
        0.94,
        "\n".join(lines),
        transform=ax_txt.transAxes,
        fontsize=9.2,
        va="top",
        ha="left",
        family="monospace",
        color="#111111",
    )

    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _read_diagnosis_path(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _merge_diagnosis(previous: Dict[str, Any], patch: Dict[str, Any], t_now: int) -> Dict[str, Any]:
    old_causal = _read_diagnosis_path(previous.get("causal_path"))
    new_causal = _read_diagnosis_path(patch.get("causal_path"))
    causal = {**old_causal, **new_causal}
    if "transition_evidence" in new_causal:
        causal["transition_evidence"] = {
            **_read_diagnosis_path(old_causal.get("transition_evidence")),
            **_read_diagnosis_path(new_causal["transition_evidence"]),
        }

    recovery = {
        **_read_diagnosis_path(previous.get("recovery_path")),
        **_read_diagnosis_path(patch.get("recovery_path")),
    }
    recovery.pop("t_recovery", None)
    if recovery:
        recovery["t_recovery"] = t_now
    return {"causal_path": causal, "recovery_path": recovery}


def _sheet_reviews_match(reviews: Any, review_ids: List[str]) -> bool:
    return (
        isinstance(reviews, list)
        and all(
            isinstance(review, dict)
            and isinstance(review.get("window"), str)
            and isinstance(review.get("assessment"), str)
            and bool(review["assessment"].strip())
            for review in reviews
        )
        and [review["window"] for review in reviews] == review_ids
    )


def _has_unnegated_match(text: str, pattern: str) -> bool:
    negations = ("not ", "no longer ", "non-", "isn't ", "isnt ", "neither ", "nor ", "rather than ", "instead of ")
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        prefix = text[max(0, m.start() - 18) : m.start()]
        if not any(prefix.endswith(neg) for neg in negations):
            return True
    return False


def _orientation_consistency_check(
    recovery: Dict[str, Any], state_summary: Dict[str, Any]
) -> Dict[str, Any]:
    """Offline diagnostic comparing `recovery_rationale` orientation claims against privileged `up_z_at_t_now`."""
    rationale = str(recovery.get("recovery_rationale") or "").lower()
    objects = state_summary.get("objects") or {}
    if not rationale or not objects:
        return {"orientation_consistent_with_state": True, "orientation_contradictions": []}
    moved = {
        name: info
        for name, info in objects.items()
        if float(info.get("delta_xyz_norm", 0.0) or 0.0) > 0.02
    }
    pool = moved or objects
    ups = [
        (name, float(info["up_z_at_t_now"]))
        for name, info in pool.items()
        if info.get("up_z_at_t_now") is not None
    ]
    if not ups:
        return {"orientation_consistent_with_state": True, "orientation_contradictions": []}

    contradictions: List[str] = []
    up_desc = ", ".join(f"{name}={val:.3f}" for name, val in ups)
    if _has_unnegated_match(rationale, r"\b(?:upright|standing)\b") and all(val < 0.5 for _, val in ups):
        contradictions.append(f"rationale claims upright/standing, but moved object up_z ({up_desc}) < 0.5")
    if _has_unnegated_match(
        rationale, r"\b(?:tipped(?:\s+over)?|on its side|lying on (?:its )?side|knocked over|side-lying)\b"
    ) and all(val >= 0.85 for _, val in ups):
        contradictions.append(f"rationale claims tipped/on-side, but moved object up_z ({up_desc}) >= 0.85")
    if _has_unnegated_match(rationale, r"\b(?:upside[- ]down|inverted)\b") and all(val > -0.2 for _, val in ups):
        contradictions.append(f"rationale claims inverted/upside-down, but moved object up_z ({up_desc}) > -0.2")
    return {
        "orientation_consistent_with_state": len(contradictions) == 0,
        "orientation_contradictions": contradictions,
    }


def _diagnosis_checks(
    causal: Dict[str, Any], recovery: Dict[str, Any], t_now: int,
    inspected_steps: set[int], queried_windows: List[Dict[str, Any]], review_ids: List[str],
) -> Dict[str, bool]:
    cause, recovery_step = causal.get("t_cause"), recovery.get("t_recovery")
    feasibility, recovery_thought = recovery.get("recovery_feasibility"), recovery.get("recovery_think")
    reviews = causal.get("window_reviews")
    transition = causal.get("transition_evidence")
    transition = transition if isinstance(transition, dict) else {}
    before_step, after_step = transition.get("before_step"), transition.get("after_step")
    transition_steps_valid = (
        type(before_step) is int and type(after_step) is int
        and 0 <= before_step < after_step <= t_now
    )
    event = causal.get("failure_event_window")
    return {
        "t_cause_lt_t_now": type(cause) is int and 0 <= cause < t_now,
        "t_cause_grounded": type(cause) is int and (
            cause in inspected_steps or any(
                w["range"][0] <= cause <= w["range"][1] and w["range"][1] - w["range"][0] <= 40
                for w in queried_windows
            )
        ),
        "intervention_before_transition": (
            transition_steps_valid and type(cause) is int and cause <= before_step
        ),
        "transition_evidence_grounded": (
            transition_steps_valid and before_step in inspected_steps and after_step in inspected_steps
            and all(
                isinstance(transition.get(key), str) and bool(transition[key].strip())
                for key in ("before_state", "after_state", "earlier_check")
            )
        ),
        "event_window_matches_transition": (
            transition_steps_valid and isinstance(event, list) and len(event) == 2
            and all(type(step) is int for step in event)
            and before_step <= event[0] <= min(event[1], after_step) and event[1] <= t_now
        ),
        "t_recovery_eq_t_now": type(recovery_step) is int and recovery_step == t_now,
        "feasibility_valid": feasibility in ("recoverable", "uncertain", "unrecoverable"),
        "recovery_think_rule_ok": (
            (feasibility == "unrecoverable" and recovery_thought is None)
            or (feasibility in ("recoverable", "uncertain") and isinstance(recovery_thought, str) and bool(recovery_thought.strip()))
        ),
        "causal_description_present": all(
            isinstance(causal.get(key), str) and causal[key].strip()
            for key in ("failure_mechanism", "counterfactual_think")
        ),
        "timeline_summaries_present": all(
            isinstance(causal.get(key), str) and causal[key].strip()
            for key in ("pre_stall_summary", "stall_interval_summary")
        ),
        "timeline_sheets_reviewed": _sheet_reviews_match(reviews, review_ids),
    }


def _diagnosis_revision_feedback(
    causal: Dict[str, Any], recovery: Dict[str, Any], failed: List[str], t_now: int,
) -> str:
    hints = []
    if not causal:
        hints.append("Include the missing causal_path.")
    else:
        evidence = _read_diagnosis_path(causal.get("transition_evidence"))
        if "transition_evidence_grounded" in failed:
            for key in ("before_step", "after_step"):
                if type(evidence.get(key)) is not int:
                    hints.append(f"Set causal_path.transition_evidence.{key} to an integer step from a directly inspected frame.")
            for key in ("before_state", "after_state", "earlier_check"):
                value = evidence.get(key)
                if not isinstance(value, str) or not value.strip():
                    hints.append(f"Set causal_path.transition_evidence.{key} to a description grounded in frames you inspected.")
            if not hints:
                hints.append("Use two directly inspected frames in chronological order for transition_evidence.before_step and after_step.")
        if "t_cause_lt_t_now" in failed or "t_cause_grounded" in failed:
            hints.append(f"Set causal_path.t_cause to a supported integer step before t_now={t_now}.")
        before = evidence.get("before_step")
        after = evidence.get("after_step")
        cause = causal.get("t_cause")
        if "intervention_before_transition" in failed and type(before) is int and type(cause) is int and cause > before:
            hints.append("Ensure causal_path.t_cause is on or before transition_evidence.before_step.")
        if "event_window_matches_transition" in failed and type(before) is int and type(after) is int:
            hints.append("Set causal_path.failure_event_window to two integer steps, with its start between the before and after frames.")
        if "timeline_summaries_present" in failed:
            hints.append("Include both causal_path.pre_stall_summary and causal_path.stall_interval_summary.")
        if "causal_description_present" in failed:
            hints.append("Include causal_path.failure_mechanism and causal_path.counterfactual_think.")
    if not recovery:
        hints.append("Include the missing recovery_path. The Inspector fills in t_recovery.")
    else:
        if "feasibility_valid" in failed:
            hints.append("Set recovery_path.recovery_feasibility to recoverable, uncertain, or unrecoverable.")
        if "recovery_think_rule_ok" in failed:
            hints.append("Set recovery_path.recovery_think to a brief assessment, or null for unrecoverable.")
    return " ".join([
        f"Diagnosis needs revision. Failed checks: {', '.join(failed)}.",
        *hints,
        "Call submit_diagnosis with only the fields you need to add or change. Other submitted fields are retained.",
    ])


class CausalInspectorHarness:
    """Multi-turn native tool-calling VLM inspector with strict <= t_now guard."""

    default_model = DEFAULT_MODEL
    protocol = VIDEO_PROTOCOL
    system_prompt = SYSTEM_PROMPT
    visual_system_prompt = VISUAL_SYSTEM_PROMPT
    visual_review_tools = VISUAL_REVIEW_TOOLS
    visual_review_instruction = "Use the attached video and sheets to describe the visible sequence."

    def __init__(
        self,
        api_config_path: Path,
        model_override: Optional[str] = None,
        max_tokens: int = 8192,
        max_queries: int = DEFAULT_MAX_QUERIES,
        max_post_budget_turns: int = 2,
        temperature: float = 0.0,
        max_retries: int = 3,
        api_key_slot: Optional[RUAApiKey] = None,
    ) -> None:
        if int(max_tokens) < 8192:
            raise ValueError(f"max_tokens must be >= 8192, got {max_tokens}")
        with open(api_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        prov_name = cfg.get("default_provider") or next(iter(cfg["providers"].keys()))
        prov = cfg["providers"][prov_name]
        self.provider_name = prov_name
        self.base_url = str(prov["base_url"]).rstrip("/")
        self.api_key_slot = api_key_slot
        self.api_key = api_key_slot.secret if api_key_slot is not None else str(prov["api_key"])
        self.model = str(model_override or self.default_model)
        self.visual_reasoning_effort = DEFAULT_VISUAL_REASONING_EFFORT if self.model == DEFAULT_MODEL else None
        self.max_tokens = int(max_tokens)
        self.max_queries = int(max_queries)
        self.max_post_budget_turns = int(max_post_budget_turns)
        self.temperature = float(temperature)
        self.max_retries = int(max_retries)

    def _safe_api_error(self, body: Any) -> str:
        if isinstance(body, dict):
            body = body.get("error", body)
            if isinstance(body, dict):
                body = body.get("message") or body.get("code") or "Gateway returned an error."
        key = self.api_key_slot or RUAApiKey("configured", self.api_key)
        return key.redact(str(body))[:600]

    def _call_chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
        *,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], float]:
        """Streaming OpenAI-compatible chat completion supporting reasoning_content + native tool_calls."""
        payload = {
            "model": self.model,
            "messages": _video_request_messages(messages),
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        endpoint = self.base_url + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            if self.api_key_slot is not None:
                self.api_key_slot.wait()
            t0 = time.perf_counter()
            try:
                with requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=(20, 180),
                    stream=True,
                ) as resp:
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
                            raise requests.HTTPError(self._safe_api_error(chunk), response=resp)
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
                if isinstance(exc, requests.HTTPError) and exc.response is not None:
                    status = exc.response.status_code
                    if 400 <= status < 500 and status not in (408, 409, 429):
                        try:
                            body = exc.response.json()
                        except ValueError:
                            body = exc.response.text
                        raise RuntimeError(f"HTTP {status}: {self._safe_api_error(body)}") from None
                last_err = exc
                wait = max(getattr(exc, "retry_after_s", 0.0), min(15.0, 2.5 * attempt))
                if self.api_key_slot is not None and isinstance(exc, ModelGatewayThrottled):
                    self.api_key_slot.defer(wait)
                print(
                    f"  [API retry {attempt}/{self.max_retries}] model={self.model} err={exc} (sleep {wait:.1f}s)",
                    flush=True,
                )
                time.sleep(wait)
        raise RuntimeError(f"VLM API failed after {self.max_retries} attempts: {last_err}")

    def _initial_evidence(
        self, db: TrajectoryDatabase, out_dir: Path, img_dir: Path,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        clip_path = out_dir / "turn0_prefix.mp4"
        clip = _make_overview_video(db, clip_path)
        sheets, blocks = _initial_timeline_sheets(db, img_dir)
        encoded = base64.b64encode(clip_path.read_bytes()).decode("ascii")
        video_block = {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}}
        return sheets, [video_block, *blocks], clip

    def _read_visual_review(
        self, raw: Any, sheets: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        review = _read_diagnosis_path(raw)
        reviews, hypothesis = review.get("window_reviews"), review.get("visual_hypothesis")
        if _sheet_reviews_match(reviews, [sheet["window"] for sheet in sheets]) and isinstance(hypothesis, str) and hypothesis.strip():
            return {"window_reviews": reviews, "visual_hypothesis": hypothesis}
        return None

    def _collect_visual_review(
        self, out_dir: Path, instruction: str, sheets: List[Dict[str, Any]], media_blocks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Finish and archive the visual-only submission before making any telemetry request."""
        review_ids = [sheet["window"] for sheet in sheets]
        text = (
            f"Task instruction: {instruction}\n"
            f"Review the timeline sheets in this order: {review_ids}. "
            f"{self.visual_review_instruction} Then submit your visual review."
        )
        messages = [{"role": "system", "content": self.visual_system_prompt}, {"role": "user", "content": []}]
        record: Dict[str, Any] = {"status": "failed", "text": text, "timeline_sheets": sheets, "turns": []}
        report_path = out_dir / "visual_review.json"
        (out_dir / "prompt_visual_review.txt").write_text(self.visual_system_prompt, encoding="utf-8")
        max_tokens = self.max_tokens
        try:
            for attempt in range(1, MAX_VISUAL_REVIEW_TURNS + 1):
                reminder = "" if attempt == 1 else "\nUse submit_visual_review once and include every field required by its schema."
                messages[1]["content"] = [{"type": "text", "text": text + reminder}, *media_blocks]
                tool_choice = "auto" if attempt == 1 else "required"
                response, latency = self._call_chat_stream(
                    messages, self.visual_review_tools, tool_choice=tool_choice, max_tokens=max_tokens,
                    reasoning_effort=self.visual_reasoning_effort,
                )
                calls = response.get("tool_calls") or []
                record["turns"].append({
                    "attempt": attempt,
                    "max_tokens": max_tokens,
                    "reasoning_effort": self.visual_reasoning_effort,
                    "latency_sec": round(latency, 3),
                    "finish_reason": response.get("finish_reason"),
                    "usage": response.get("usage") or {},
                    "content": response.get("content"),
                    "tool_calls": calls,
                })
                if response.get("finish_reason") == "length":
                    if max_tokens >= VISUAL_RETRY_TOKENS:
                        break
                    max_tokens = VISUAL_RETRY_TOKENS
                    continue
                if len(calls) != 1:
                    continue
                function = calls[0].get("function") or {}
                if function.get("name") != "submit_visual_review":
                    continue
                arguments = function.get("arguments")
                try:
                    raw = json.loads(arguments) if isinstance(arguments, str) else arguments
                except ValueError:
                    continue
                review = self._read_visual_review(raw, sheets)
                if review is not None:
                    record["status"] = "submitted"
                    record["review"] = review
                    return record
            raise RuntimeError("Visual review did not produce a valid submission. Diagnosis was not started.")
        except Exception as exc:
            record["error"] = self._safe_api_error(str(exc))
            raise
        finally:
            report_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    def inspect_episode(self, episode_dir: Path, out_dir: Path) -> Dict[str, Any]:
        """Run full multi-turn active causal inspection on one failed episode and archive everything."""
        db = TrajectoryDatabase(episode_dir)
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        img_dir = out_dir / "inspected_images"
        if img_dir.exists():
            shutil.rmtree(img_dir)
        img_dir.mkdir(parents=True, exist_ok=True)

        timeline_sheets, media, clip = self._initial_evidence(db, out_dir, img_dir)
        review_ids = [sheet["window"] for sheet in timeline_sheets]
        visual_record = self._collect_visual_review(out_dir, db.instruction, timeline_sheets, media)
        visual_review = visual_record["review"]

        (out_dir / "prompt_system.txt").write_text(self.system_prompt, encoding="utf-8")
        overview = db.get_initial_overview()
        # Count exact frames from the sheets and tools. The provider can sample the video.
        inspected_steps = {s for sheet in timeline_sheets for s in sheet["frames"]}
        queried_windows: List[Dict[str, Any]] = []

        turn0_blocks, turn0_text = _build_turn0_message(
            overview, self.max_queries, clip["end_step"] if clip is not None else None, visual_review, media,
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": turn0_blocks},
        ]

        trace_turns: List[Dict[str, Any]] = [
            {
                "turn": 0,
                "role": "user_initial_overview",
                "text": turn0_text,
                **({"video_input": clip} if clip is not None else {}),
                "timeline_sheets": timeline_sheets,
                "visual_review_file": "visual_review.json",
                "queries_used": 0,
                "queries_remaining": self.max_queries,
            }
        ]

        queries_used = 0
        post_budget_turns = 0
        over_budget_interceptions = 0
        consecutive_length_trunc = 0
        truncated_turns = 0
        submitted_payload: Optional[Dict[str, Any]] = None
        attempted_payload: Optional[Dict[str, Any]] = None
        total_tokens = {
            kind: sum(int(turn["usage"].get(f"{kind}_tokens", 0) or 0) for turn in visual_record["turns"])
            for kind in ("prompt", "completion", "total")
        }
        total_latency_sec = sum(turn["latency_sec"] for turn in visual_record["turns"])

        def archive_trace() -> None:
            trace_archive = {
                "episode_name": db.episode_name,
                "task_name": db.task_name,
                "seed": db.seed,
                "model": self.model,
                "visual_reasoning_effort": self.visual_reasoning_effort,
                "diagnosis_reasoning_effort": None,
                "protocol": self.protocol,
                "max_tokens": self.max_tokens,
                "max_queries": self.max_queries,
                "queries_used": queries_used,
                "truncated_turns": truncated_turns,
                "over_budget_interceptions": over_budget_interceptions,
                "t_stall": db.t_stall,
                "t_now": db.t_now,
                "inspected_steps": sorted(inspected_steps),
                "queried_windows": queried_windows,
                "total_tokens": total_tokens,
                "total_latency_sec": round(total_latency_sec, 3),
                "turns": trace_turns,
            }
            (out_dir / "conversation_trace.json").write_text(
                json.dumps(trace_archive, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        max_loop_turns = self.max_queries + self.max_post_budget_turns + 4
        for turn_idx in range(1, max_loop_turns + 1):
            # After budget exhausted, keep full tools registered so we can gently intercept if model tries again,
            # OR enforce fallback counter.
            tool_choice = "required" if consecutive_length_trunc else "auto"
            tools = TOOL_SCHEMAS if attempted_payload is None else REVISION_TOOL_SCHEMAS
            try:
                resp, latency = self._call_chat_stream(messages, tools, tool_choice=tool_choice)
            except Exception as exc:
                trace_turns.append({"turn": turn_idx, "api_error": self._safe_api_error(str(exc))})
                archive_trace()
                raise
            total_latency_sec += latency
            usage = resp.get("usage") or {}
            total_tokens["prompt"] += int(usage.get("prompt_tokens", 0) or 0)
            total_tokens["completion"] += int(usage.get("completion_tokens", 0) or 0)
            total_tokens["total"] += int(usage.get("total_tokens", 0) or 0)

            tool_calls = resp.get("tool_calls") or []
            fin_reason = resp.get("finish_reason")
            turn_record: Dict[str, Any] = {
                "turn": turn_idx,
                "latency_sec": round(latency, 3),
                "finish_reason": fin_reason,
                "usage": usage,
                "tool_choice": tool_choice,
                "reasoning_content": resp.get("reasoning_content"),
                "content": resp.get("content"),
                "tool_calls": [],
            }

            if fin_reason == "length":
                truncated_turns += 1
                consecutive_length_trunc += 1
                nudge = (
                    f"Your previous response hit the token limit before completing a tool call. "
                    f"Keep reasoning to 2–3 short sentences and immediately call one tool "
                    f"(`inspect_frames`, `inspect_actions`, or `submit_diagnosis`; "
                    f"remaining queries: {max(0, self.max_queries - queries_used)}/{self.max_queries}, t_now={db.t_now})."
                )
                turn_record["unexecuted_tool_calls"] = tool_calls
                turn_record["nudge"] = nudge
                messages.append({"role": "assistant", "content": "[Previous response was cut off before a complete tool turn.]"})
                messages.append({"role": "user", "content": nudge})
                trace_turns.append(turn_record)
                if consecutive_length_trunc >= 3:
                    break
                continue

            consecutive_length_trunc = 0
            parsed_calls = []
            replayable_calls = []
            for index, tc in enumerate(tool_calls):
                if not tc.get("id"):
                    tc["id"] = f"call_{turn_idx}_{index}"
                function = tc.get("function") or {}
                raw_args = function.get("arguments")
                try:
                    parsed_args = json.loads(raw_args)
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Expected a JSON object")
                except (TypeError, ValueError) as exc:
                    parsed_calls.append((tc, {"_parse_error": str(exc), "_raw": raw_args}, False))
                else:
                    parsed_calls.append((tc, parsed_args, True))
                    replayable_calls.append(tc)
            if replayable_calls:
                messages.append({"role": "assistant", "content": resp.get("content"), "tool_calls": replayable_calls})
            elif resp.get("content"):
                messages.append({"role": "assistant", "content": resp["content"]})

            if not tool_calls:
                # Model replied in plain text without calling a tool -> nudge it to call submit_diagnosis
                if queries_used >= self.max_queries:
                    post_budget_turns += 1
                nudge = (
                    f"Please call the `submit_diagnosis` tool with your structured JSON diagnosis "
                    f"(Remaining query attempts: {max(0, self.max_queries - queries_used)}/{self.max_queries}; "
                    f"`submit_diagnosis` does not consume query attempts)."
                )
                messages.append({"role": "user", "content": nudge})
                turn_record["nudge"] = nudge
                trace_turns.append(turn_record)
                if post_budget_turns >= self.max_post_budget_turns:
                    break
                continue

            hit_budget_this_turn = False
            frame_sheets = []
            invalid_calls = []
            for tc, parsed_args, valid_json in parsed_calls:
                tc_id = tc["id"]
                fn_name = (tc.get("function") or {}).get("name", "")
                tc_log: Dict[str, Any] = {"id": tc_id, "name": fn_name, "args": parsed_args}
                if not valid_json:
                    tc_log["status"] = "invalid_args"
                    turn_record["tool_calls"].append(tc_log)
                    invalid_calls.append(fn_name)
                    continue

                if fn_name == "submit_diagnosis":
                    attempted_payload = _merge_diagnosis(attempted_payload or {}, parsed_args, db.t_now)
                    causal = attempted_payload["causal_path"]
                    recovery = attempted_payload["recovery_path"]
                    checks = _diagnosis_checks(
                        {**causal, "window_reviews": visual_review["window_reviews"]},
                        recovery, db.t_now, inspected_steps, queried_windows, review_ids,
                    )
                    failed = [check for check, passed in checks.items() if not passed]
                    if failed:
                        tc_log["status"] = "validation_failed"
                        tc_log["failed_checks"] = failed
                        content = _diagnosis_revision_feedback(causal, recovery, failed, db.t_now)
                    else:
                        tc_log["status"] = "accepted"
                        content = "Diagnosis accepted and recorded."
                        submitted_payload = attempted_payload
                    tc_log["response_text"] = content
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": content})
                    turn_record["tool_calls"].append(tc_log)
                    continue

                if fn_name in ("inspect_frames", "inspect_actions"):
                    if queries_used >= self.max_queries:
                        # Gentle over-budget interception (NEVER crash!)
                        over_budget_interceptions += 1
                        hit_budget_this_turn = True
                        intercept_msg = (
                            f"You only had {self.max_queries} query attempts (0/{self.max_queries} remaining, all used). "
                            f"Please analyze based on the evidence you have already gathered and call `submit_diagnosis` "
                            f"to submit your final diagnosis."
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": intercept_msg})
                        tc_log["status"] = "intercepted_over_budget"
                        tc_log["response_text"] = intercept_msg
                        turn_record["tool_calls"].append(tc_log)
                        continue

                    try:
                        raw_start = parsed_args.get("start_step", 0)
                        raw_end = parsed_args.get("end_step", db.t_now)
                        if raw_start is None or raw_end is None or isinstance(raw_start, bool) or isinstance(raw_end, bool):
                            raise TypeError("start_step and end_step must be integers")
                        q_start = int(raw_start)
                        q_end = int(raw_end)
                        if fn_name == "inspect_frames":
                            raw_n = parsed_args.get("num_frames", 5)
                            if raw_n is None or isinstance(raw_n, bool):
                                raise TypeError("num_frames must be an integer")
                            q_extra = int(raw_n)
                        else:
                            raw_st = parsed_args.get("stride", 1)
                            if raw_st is None or isinstance(raw_st, bool):
                                raise TypeError("stride must be an integer")
                            q_extra = int(raw_st)
                    except (TypeError, ValueError) as exc:
                        err_msg = f"Invalid arguments for {fn_name}: {exc}. Pass valid integer arguments."
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                        tc_log["status"] = "invalid_args"
                        turn_record["tool_calls"].append(tc_log)
                        continue

                    queries_used += 1
                    remaining = self.max_queries - queries_used

                    if fn_name == "inspect_frames":
                        res = db.inspect_frames(
                            start_step=q_start,
                            end_step=q_end,
                            num_frames=q_extra,
                        )
                        inspected_steps.update(res["returned_steps"])
                        queried_windows.append(
                            {"turn": turn_idx, "tool": "inspect_frames", "range": res["effective_range"], "steps": res["returned_steps"]}
                        )
                        img_files = []
                        for st, wm_rgb in res["frames"]:
                            fname = f"turn{turn_idx}_step{st:04d}.jpg"
                            Image.fromarray(wm_rgb).save(img_dir / fname, format="JPEG", quality=88)
                            img_files.append(fname)
                        sheet_name = f"turn{turn_idx}_query{queries_used:02d}_sheet.jpg"
                        frame_sheets.append({"type": "text", "text": f"Query {queries_used}, steps={res['returned_steps']}."})
                        frame_sheets.append(_save_frame_sheet(res["frames"], img_dir / sheet_name))
                        notes_str = (" ".join(res["clamped_notes"]) + "\n") if res["clamped_notes"] else ""
                        txt = (
                            f"{notes_str}"
                            f"Query {queries_used} selected {len(res['returned_steps'])} watermarked frames for range "
                            f"{res['effective_range']}: steps={res['returned_steps']}. See its labeled frame sheet.\n"
                            f"Remaining query attempts: {remaining}/{self.max_queries} "
                            f"(submit_diagnosis is separate and does not consume query attempts)."
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": txt})
                        tc_log.update(
                            {
                                "status": "ok",
                                "effective_range": res["effective_range"],
                                "returned_steps": res["returned_steps"],
                                "clamped_notes": res["clamped_notes"],
                                "saved_images": img_files,
                                "frame_sheet": sheet_name,
                                "queries_used": queries_used,
                                "queries_remaining": remaining,
                            }
                        )
                    else:  # inspect_actions
                        res = db.inspect_actions(
                            start_step=q_start,
                            end_step=q_end,
                            stride=q_extra,
                        )
                        queried_windows.append(
                            {"turn": turn_idx, "tool": "inspect_actions", "range": res["effective_range"], "stride": res["effective_stride"]}
                        )
                        notes_str = (" ".join(res["clamped_notes"]) + "\n") if res["clamped_notes"] else ""
                        txt = (
                            f"{notes_str}"
                            f"Action telemetry for steps {res['effective_range']} (stride={res['effective_stride']}):\n"
                            f"{res['table_text']}\n\n"
                            f"Remaining query attempts: {remaining}/{self.max_queries} "
                            f"(submit_diagnosis is separate and does not consume query attempts)."
                        )
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": txt})
                        tc_log.update(
                            {
                                "status": "ok",
                                "effective_range": res["effective_range"],
                                "effective_stride": res["effective_stride"],
                                "clamped_notes": res["clamped_notes"],
                                "queries_used": queries_used,
                                "queries_remaining": remaining,
                            }
                        )
                    turn_record["tool_calls"].append(tc_log)
                else:
                    err_msg = f"Unknown tool `{fn_name}`. Valid tools: inspect_frames, inspect_actions, submit_diagnosis."
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                    tc_log["status"] = "unknown_tool"
                    turn_record["tool_calls"].append(tc_log)

            if frame_sheets:
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": "Frame sheets from the inspect_frames tool results in this turn. Read each sheet left to right, top to bottom."},
                    *frame_sheets,
                ]})
            if invalid_calls and submitted_payload is None:
                reminder = f"The tool call(s) for {', '.join(invalid_calls)} could not be executed. Retry with a valid JSON object."
                if "submit_diagnosis" in invalid_calls and attempted_payload is not None:
                    reminder += " For submit_diagnosis, include only the fields that need revision. Previously submitted fields are retained."
                messages.append({"role": "user", "content": reminder})
                turn_record["nudge"] = reminder
            trace_turns.append(turn_record)
            if submitted_payload is not None:
                break
            if hit_budget_this_turn:
                post_budget_turns += 1
                if post_budget_turns >= self.max_post_budget_turns:
                    break

        archive_trace()

        # Validate dual-track decision & attach offline generic state summary
        state_summary = db.extract_generic_state_summary()
        payload = submitted_payload or attempted_payload or {}
        cp = _read_diagnosis_path(payload.get("causal_path"))
        cp = {**cp, "window_reviews": visual_review["window_reviews"]}
        rp = _read_diagnosis_path(payload.get("recovery_path"))
        checks = _diagnosis_checks(cp, rp, db.t_now, inspected_steps, queried_windows, review_ids)
        orient_diag = _orientation_consistency_check(rp, state_summary)

        parsed_record = {
            "episode_name": db.episode_name,
            "task_name": db.task_name,
            "seed": db.seed,
            "model": self.model,
            "visual_reasoning_effort": self.visual_reasoning_effort,
            "diagnosis_reasoning_effort": None,
            **({"video_input": clip} if clip is not None else {}),
            "timeline_sheets": timeline_sheets,
            "visual_review_file": "visual_review.json",
            "t_stall": db.t_stall,
            "t_now": db.t_now,
            "trigger_reason": db.trigger_reason,
            "queries_used": queries_used,
            "max_queries": self.max_queries,
            "truncated_turns": truncated_turns,
            "over_budget_interceptions": over_budget_interceptions,
            "queried_windows": queried_windows,
            "inspected_steps_count": len(inspected_steps),
            "causal_path": cp,
            "recovery_path": rp,
            "generic_state_summary": state_summary,
            "total_tokens": total_tokens,
            "total_latency_sec": round(total_latency_sec, 3),
            "_validation": {
                "submitted": attempted_payload is not None,
                **checks,
                **orient_diag,
                "all_valid": submitted_payload is not None and all(checks.values()),
            },
        }
        (out_dir / "parsed_decision.json").write_text(
            json.dumps(parsed_record, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Matplotlib's shared plotting state is not thread-safe.
        with _PLOT_LOCK:
            save_inspector_summary_board(
                save_path=out_dir / "inspector_summary.png",
                db=db,
                model_name=self.model,
                decision=parsed_record,
                state_summary=state_summary,
                queries_used=queries_used,
                max_queries=self.max_queries,
                total_tokens=total_tokens,
                total_latency_sec=total_latency_sec,
            )
        return parsed_record


def main(harness_type: type[CausalInspectorHarness] = CausalInspectorHarness) -> int:
    parser = argparse.ArgumentParser(description="Dual-Track Causal Inspector")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument("--rollout-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--model", type=str, default=harness_type.default_model)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-queries", type=int, default=DEFAULT_MAX_QUERIES)
    parser.add_argument("--episodes", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=1, help="Maximum number of concurrent inspections")
    parser.add_argument("--api-keys", type=Path, help="Private file with numbered API keys rotated in dequeue order")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    result = run_batch(
        rollout_dir=Path(args.rollout_dir).resolve(),
        out_root=Path(args.output_dir).resolve(),
        api_config_path=Path(args.etude_root).resolve() / "configs/api.yaml",
        model=args.model, max_tokens=args.max_tokens, max_queries=args.max_queries,
        episodes=args.episodes, workers=args.workers, api_keys_path=args.api_keys,
        harness_type=harness_type,
    )
    return int(bool(result["errors"]))


def run_batch(
    rollout_dir: Path, out_root: Path, api_config_path: Path, model: str = DEFAULT_MODEL,
    max_tokens: int = 8192, max_queries: int = DEFAULT_MAX_QUERIES, episodes: Optional[List[str]] = None,
    workers: int = 1, api_keys_path: Optional[Path] = None,
    *, harness_type: type[CausalInspectorHarness] = CausalInspectorHarness,
) -> Dict[str, Any]:
    """Inspect failed episodes with the selected key held for the entire episode."""
    if workers < 1:
        raise ValueError("Inspector worker count must be at least 1.")
    out_root.mkdir(parents=True, exist_ok=True)

    summary = json.loads((rollout_dir / "summary.json").read_text(encoding="utf-8"))
    fail_dirs: List[Path] = []
    for ep in summary["episodes"]:
        if not ep["success"]:
            name = Path(ep["paths"]["episode_dir"]).name
            if episodes is None or name in episodes:
                fail_dirs.append(rollout_dir / name)
    if len(set(fail_dirs)) != len(fail_dirs):
        raise ValueError("Rollout summary contains duplicate failed episodes.")

    harness = harness_type(
        api_config_path=api_config_path, model_override=model,
        max_tokens=max_tokens, max_queries=max_queries,
    )
    keys = load_rua_api_keys(api_keys_path) if api_keys_path is not None else ()
    pending = RUAJobQueue(
        [(i, "inspector", {"episode_name": ep_dir.name}) for i, ep_dir in enumerate(fail_dirs)],
        keys, out_root / "api_dispatch.jsonl",
    )
    num_workers = min(workers, len(fail_dirs))
    print(
        f"[Inspector] protocol={harness.protocol} | model={harness.model} | max_tokens={harness.max_tokens} | "
        f"max_queries={harness.max_queries} | episodes={len(fail_dirs)} | workers={num_workers}",
        flush=True,
    )

    def inspect_next() -> Tuple[int, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        (index, _, _), key = pending.take()
        ep_dir = fail_dirs[index]
        print(
            f"\n[{index + 1}/{len(fail_dirs)}] Inspecting {ep_dir.name} with {harness.model}...",
            flush=True,
        )
        agent = harness if key is None else harness_type(
            api_config_path=api_config_path, model_override=model, max_tokens=max_tokens,
            max_queries=max_queries, api_key_slot=key,
        )
        try:
            return index, agent.inspect_episode(ep_dir, out_root / ep_dir.name), None
        except Exception as error:
            detail = str(error)
            if key is not None:
                detail = key.redact(detail)
            elif agent.api_key:
                detail = detail.replace(agent.api_key, "[REDACTED]")
            return index, None, {
                "episode_name": ep_dir.name, "key_alias": key.alias if key is not None else None,
                "error_type": type(error).__name__, "error": detail,
            }

    finished = {}
    errors = {}
    if num_workers:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(inspect_next) for _ in fail_dirs]
            for future in as_completed(futures):
                index, rec, error = future.result()
                if error is not None:
                    errors[index] = error
                    print(f"[Inspector] {error['episode_name']} failed: {error['error']}", flush=True)
                else:
                    finished[index] = rec
                    cp = rec["causal_path"]
                    rp = rec["recovery_path"]
                    tok = rec["total_tokens"]
                    print(
                        f"[Inspector] {rec['episode_name']} | q={rec['queries_used']}/{rec['max_queries']} | "
                        f"t_cause={cp.get('t_cause')} (t_stall={rec.get('t_stall')}, t_now={rec.get('t_now')}) | "
                        f"mech={cp.get('failure_mechanism')} | rec={rp.get('recovery_feasibility')}@{rp.get('t_recovery')} | "
                        f"objs=[{_format_objects_compact(rec['generic_state_summary'], max_items=2)}] | "
                        f"tok={tok['prompt']}+{tok['completion']} | time={rec['total_latency_sec']:.1f}s | "
                        f"valid={rec['_validation']['all_valid']}\n"
                        f"  -> cf_think:  {cp.get('counterfactual_think')}\n"
                        f"  -> rec_think: {rp.get('recovery_think')}", flush=True,
                    )
    results = [finished[i] for i in sorted(finished)]

    summary_out = {
        "model": harness.model,
        "visual_reasoning_effort": harness.visual_reasoning_effort,
        "diagnosis_reasoning_effort": None,
        "protocol": harness.protocol,
        "max_tokens": harness.max_tokens,
        "max_queries": harness.max_queries,
        "num_inspected": len(results),
        "num_valid": sum(1 for r in results if r["_validation"]["all_valid"]),
        "num_workers": num_workers, "num_requested": len(fail_dirs),
        "recovery_counts": {
            k: sum(1 for r in results if (r.get("recovery_path") or {}).get("recovery_feasibility") == k)
            for k in ("recoverable", "uncertain", "unrecoverable")
        },
        "episodes": results,
        "errors": [errors[i] for i in sorted(errors)],
    }
    summary_path = out_root / "inspector_summary.json"
    summary_tmp = summary_path.with_suffix(".json.tmp")
    summary_tmp.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_tmp.replace(summary_path)
    print(f"\n[CausalInspector v2] Inspected {len(results)}/{len(fail_dirs)}. Summary: {summary_path}", flush=True)
    return summary_out


if __name__ == "__main__":
    raise SystemExit(main())
