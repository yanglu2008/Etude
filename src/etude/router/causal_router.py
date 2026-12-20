"""VLM Causal Router (Step 2A): dense watermarked frame sampling, API routing, full archival, and inspection board."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import textwrap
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
import torch
import yaml

from etude.serving.vlm_http import check_model_response
from PIL import Image

ETUDE_ROOT = Path(__file__).resolve().parents[3]


SYSTEM_PROMPT = """You are an expert robotic manipulation failure analyst for a bimanual AgileX robot performing tabletop manipulation tasks in RoboTwin 2.0.

Your job is to inspect a chronological sequence of watermarked head-camera frames from a FAILED episode, together with ProgressHead stall-anchor timestamps (`t_stall` and `t_now`), and perform strict CAUSAL ROUTING:

1. Determine whether the failure at `t_now` is:
   - **REVERSIBLE (`"is_reversible": true`)**: At `t_now`, the object is STILL in a clean, stable, graspable configuration inside the workspace (e.g., upright on the table with no severe tipping/wedging, or securely held in the gripper merely slightly misaligned with the rack hook) such that an expert motion planner taking over IN-PLACE at `t_now` can cleanly finish the task WITHOUT needing to undo an earlier physical mishap. In this case, `t_target` MUST equal `t_now`.
   - **IRREVERSIBLE (`"is_reversible": false`)**: STRICTLY BEFORE `t_now`, a critical causal deviation / point-of-no-return ALREADY occurred (for example: the mug slipped out of the gripper during lift/handover/hanging, got knocked or tipped onto its side, rolled or got wedged against the rack base, or was flung toward the far table edge) — making recovery at `t_now` impossible or significantly compromised compared to preventing the error before it happened. In this case, you MUST locate the exact pre-disaster critical frame `t_cause` strictly satisfying `t_cause < t_now`: choose the frame JUST BEFORE the fatal slip, drop, knock-over, or bad contact begins, while the mug is still intact, upright, or stably controlled so a preventive correction at `t_cause` can avert the failure.

2. Grounding rules (STRICT):
   - Every image has its exact physical simulation step printed in the top-left badge (e.g., `step=256`, `step=320 [t_stall]`, `step=384 [t_now]`). Read the printed `step=...` numbers carefully—DO NOT guess or count frame indices from 0.
   - You MUST pick `t_target` directly from the exact `step` integers provided in the frame list!
   - If `"is_reversible": true`, then `t_target` MUST equal `t_now`.
   - If `"is_reversible": false`, then `t_target` MUST be strictly less than `t_now` (`t_target < t_now`), pointing to the pre-disaster critical frame `t_cause` (note: `t_cause` can be BEFORE `t_stall` if the mug had already tipped or dropped before ProgressHead detected the stall!).
   - Be brutally honest and physically grounded: do NOT mark a tipped/fallen/wedged/flung mug as reversible just because it is still visible on the table!

3. Output format (STRICT JSON ONLY):
Return ONLY a single valid JSON object (no extra commentary outside JSON) with these exact keys:
{
  "is_reversible": <true or false>,
  "failure_type": "<short snake_case tag, e.g., slip_during_hanging, knocked_over_at_rack, dropped_during_handover, flung_to_table_edge, grasp_miss_air, hook_alignment_stall, gripper_collision_stall>",
  "t_target": <exact integer step from the provided watermarked frames>,
  "reasoning_summary": "<2-4 concise sentences explaining (a) what happened chronologically citing exact step=... numbers, (b) why the state at t_now is reversible or irreversible, and (c) why t_target is the exact optimal intervention/takeover frame>",
  "counterfactual_think": "<concise structured reflection string for VLA training: if irreversible, strictly follow '[Visual contact/pose anomaly at t_cause] -> [Counterfactual physical consequence if unaddressed] -> [Preventive corrective action at t_cause]'; if reversible, strictly follow '[Current stall/deviation diagnosis at t_now] -> [In-place recovery action direction]'>"
}"""


def load_video_frames(video_path: Path, step_indices: Sequence[int]) -> Dict[int, np.ndarray]:
    """Decode specific 0-indexed frames from `full_video.mp4` as RGB uint8 arrays."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise RuntimeError(f"Video contains no readable frames: {video_path}")
        wanted = sorted(set(max(0, min(int(s), total_frames - 1)) for s in step_indices))
        frames: Dict[int, np.ndarray] = {}
        for idx in wanted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed reading frame {idx} from {video_path}")
            frames[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return frames
    finally:
        cap.release()


def select_router_frame_steps(
    total_steps: int,
    t_stall: int,
    t_now: int,
    pre_stall_window: int = 160,
    n_early: int = 2,
    n_pre_stall: int = 5,
    n_stall_to_now: int = 4,
    n_post_now: int = 2,
) -> List[int]:
    """Select ~16 strictly ordered frame steps densely covering pre-stall, [t_stall, t_now], and outcome.

    Phase 1: [0, win_start) -> n_early frames (always includes step 0)
    Phase 2: [win_start, t_stall] -> n_pre_stall dense frames (always includes t_stall)
    Phase 3: (t_stall, t_now] -> n_stall_to_now dense frames (always includes t_now)
    Phase 4: (t_now, total_steps] -> n_post_now outcome frames (always includes total_steps)
    """
    t_end = int(total_steps)
    t_s = max(0, min(int(t_stall), t_end))
    t_n = max(t_s, min(int(t_now), t_end))

    win_start = max(0, t_s - int(pre_stall_window))

    steps: List[int] = [0, t_s, t_n, t_end]

    # Phase 1: early context
    if win_start > 16:
        early_pts = np.linspace(0, win_start, n_early + 1, endpoint=False).round().astype(int).tolist()
        steps.extend(early_pts)

    # Phase 2: dense pre-stall critical window [win_start, t_stall]
    if t_s > win_start:
        pre_pts = np.linspace(win_start, t_s, n_pre_stall).round().astype(int).tolist()
        steps.extend(pre_pts)

    # Phase 3: dense stall-to-alarm window [t_stall, t_now]
    if t_n > t_s:
        mid_pts = np.linspace(t_s, t_n, n_stall_to_now + 1)[1:].round().astype(int).tolist()
        steps.extend(mid_pts)

    # Phase 4: post-alarm outcome (t_now, total_steps]
    if t_end > t_n:
        post_pts = np.linspace(t_n, t_end, n_post_now + 1)[1:].round().astype(int).tolist()
        steps.extend(post_pts)

    # Deduplicate and sort strictly ascending
    unique_steps = sorted(set(max(0, min(int(s), t_end)) for s in steps))
    return unique_steps


def render_watermarked_frame(
    rgb: np.ndarray,
    step: int,
    t_stall: Optional[int] = None,
    t_now: Optional[int] = None,
    total_steps: Optional[int] = None,
    out_size: Tuple[int, int] = (320, 240),
) -> np.ndarray:
    """Keep crisp native camera resolution and burn a high-contrast top-left `step=XXX` badge."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if (arr.shape[1], arr.shape[0]) != tuple(out_size):
        img = cv2.resize(arr, out_size, interpolation=cv2.INTER_AREA)
    else:
        img = arr.copy()
    tags: List[str] = []
    badge_bg = (15, 15, 15)
    text_color = (255, 255, 255)
    border_color = (220, 220, 220)

    if t_stall is not None and step == t_stall:
        tags.append("t_stall")
        badge_bg = (165, 25, 25)
        border_color = (255, 110, 110)
    if t_now is not None and step == t_now:
        tags.append("t_now")
        badge_bg = (185, 115, 0)
        text_color = (255, 255, 255)
        border_color = (255, 225, 70)
    if total_steps is not None and step == total_steps and not tags:
        tags.append("end")
        badge_bg = (55, 55, 85)

    label = f"step={step}" + (f" [{'/'.join(tags)}]" if tags else "")

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad_x, pad_y = 6, 4
    x0, y0 = 4, 4
    x1, y1 = x0 + tw + 2 * pad_x, y0 + th + baseline + 2 * pad_y

    cv2.rectangle(img, (x0, y0), (x1, y1), badge_bg, thickness=-1)
    cv2.rectangle(img, (x0, y0), (x1, y1), border_color, thickness=1)
    cv2.putText(
        img,
        label,
        (x0 + pad_x, y0 + pad_y + th),
        font,
        font_scale,
        text_color,
        thickness,
        lineType=cv2.LINE_AA,
    )
    return img


def build_user_prompt(
    task_name: str,
    seed: int,
    instruction: str,
    total_steps: int,
    t_stall: int,
    t_now: int,
    trigger_reason: str,
    chunk_steps: Sequence[int],
    chunk_prog: Sequence[float],
    chunk_delta: Sequence[float],
    sampled_steps: Sequence[int],
) -> str:
    """Build exact user prompt including ProgressHead telemetry and watermarked step index."""
    # Compact ProgressHead timeline up to t_now + a few post-alarm readings
    prog_lines = []
    for st, p, dp in zip(chunk_steps, chunk_prog, chunk_delta):
        marker = ""
        if st == t_stall:
            marker = " <-- [t_stall]"
        elif st == t_now:
            marker = " <-- [t_now: ProgressHead ALARM]"
        prog_lines.append(f"  step={int(st):3d}: p={float(p):.3f}, window_delta={float(dp):+.3f}{marker}")
    prog_table = "\n".join(prog_lines)

    step_tags = []
    for s in sampled_steps:
        if s == t_stall and s == t_now:
            step_tags.append(f"step={s} [t_stall/t_now]")
        elif s == t_stall:
            step_tags.append(f"step={s} [t_stall]")
        elif s == t_now:
            step_tags.append(f"step={s} [t_now]")
        elif s == total_steps:
            step_tags.append(f"step={s} [end]")
        else:
            step_tags.append(f"step={s}")
    frame_list_str = ", ".join(step_tags)

    task_pattern_line = (
        "- Standard dual-arm execution pattern for `hanging_mug`: (1) Left arm picks up the mug, rotates/places it near table center; "
        "(2) Right arm grasps the upright mug cleanly and hangs its handle onto the wooden/metal rack hook on the right.\n"
        if task_name == "hanging_mug"
        else ""
    )
    return (
        f"## Failed Episode Context\n"
        f"- Task: `{task_name}` (seed={seed}, episode FAILED at step={total_steps})\n"
        f"- Task instruction: \"{instruction}\"\n"
        f"{task_pattern_line}"
        f"- ProgressHead online stall monitor triggered at **`t_now={t_now}`** with causal stall-onset anchor **`t_stall={t_stall}`**.\n"
        f"- Trigger reason: `{trigger_reason}`\n\n"
        f"## ProgressHead Curve (per 32-step chunk)\n"
        f"{prog_table}\n\n"
        f"## Provided Watermarked Images ({len(sampled_steps)} chronological frames)\n"
        f"Frames attached in exact chronological order:\n"
        f"[{frame_list_str}]\n\n"
        f"## Core Causal Routing Question\n"
        f"The robot detected task stall/regression at `t_now={t_now}` (with ProgressHead onset `t_stall={t_stall}`). "
        f"Carefully inspect the frames BEFORE `t_now`, AT `t_now`, and the failure outcome AFTER `t_now`:\n"
        f"1. At `t_now={t_now}`, is the current situation still cleanly recoverable IN-PLACE (`is_reversible: true`, `t_target = {t_now}`), "
        f"OR did an irreversible causal deviation / point-of-no-return ALREADY happen BEFORE `t_now` (`is_reversible: false`, requiring rollback to the pre-disaster critical frame `t_cause < {t_now}` just BEFORE the fatal slip/drop/knock-over/bad-contact started)?\n"
        f"2. Remember: if the mug was already dropped, knocked onto its side, wedged against the rack base, or flung before `t_now`, trace back through the earlier watermarked frames (including frames BEFORE `t_stall={t_stall}` if needed!) to pick the exact `step` just BEFORE things went wrong.\n"
        f"3. Return ONLY the strict JSON object specified in the system prompt, choosing `t_target` from the exact watermarked `step` values above."
    )


def extract_json_object(text: Optional[str]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Robustly parse JSON object from VLM response content."""
    if not text or not text.strip():
        return None, "empty_content"
    s = text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    else:
        first_brace = s.find("{")
        last_brace = s.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            s = s[first_brace : last_brace + 1]
    try:
        obj = json.loads(s)
        if not isinstance(obj, dict):
            return None, "json_not_object"
        return obj, "ok"
    except Exception as exc:
        return None, f"json_decode_error: {exc}"


def save_input_grid(images: Sequence[np.ndarray], save_path: Path) -> None:
    """Save a 4-column overview grid of all exact watermarked images sent to VLM."""
    n = len(images)
    cols = 4
    rows = int(np.ceil(n / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.0, rows * 3.1), dpi=110)
    axes_arr = np.atleast_2d(axes)
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes_arr[r, c]
        if idx < n:
            ax.imshow(images[idx])
        ax.axis("off")
    plt.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_router_inspect_board(
    save_path: Path,
    video_path: Path,
    ep_name: str,
    seed: int,
    model_name: str,
    t_stall: int,
    t_now: int,
    total_steps: int,
    decision: Dict[str, Any],
    usage: Dict[str, Any],
    latency_sec: float,
    delta_pre: int = 24,
) -> None:
    """Render human visual inspection board: [t_cause-Δ, t_cause(RED), t_stall, t_now(YELLOW), outcome] + text."""
    is_rev = bool(decision.get("is_reversible", False))
    raw_target = decision.get("t_target")
    t_target = int(raw_target) if isinstance(raw_target, (int, float)) else int(t_now)
    t_target = max(0, min(t_target, total_steps))
    t_pre = max(0, t_target - int(delta_pre))

    panel_specs = [
        (t_pre, f"t_target - {delta_pre}\nstep={t_pre}", None),
        (t_target, f"{'t_target (=t_now)' if is_rev else 't_cause (TARGET)'}\nstep={t_target}", "#e74c3c"),
        (t_stall, f"ProgressHead t_stall\nstep={t_stall}", "#3498db"),
        (t_now, f"ProgressHead t_now\nstep={t_now}", "#f1c40f"),
        (total_steps, f"Failure Outcome\nstep={total_steps}", "#7f8c8d"),
    ]
    needed_steps = [s for s, _, _ in panel_specs]
    frames = load_video_frames(video_path, needed_steps)

    fig = plt.figure(figsize=(18.5, 7.6), dpi=130)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1.05], hspace=0.22, wspace=0.08)

    verdict_str = "REVERSIBLE (In-Place @ t_now)" if is_rev else f"IRREVERSIBLE (Rollback -> t_cause={t_target} < t_now={t_now})"
    verdict_color = "#1e8449" if is_rev else "#c0392b"
    fig.suptitle(
        f"{ep_name} | seed={seed} | model={model_name} | {verdict_str}",
        fontsize=13,
        fontweight="bold",
        color=verdict_color,
        y=0.98,
    )

    max_frame_idx = max(frames.keys())
    for col, (st, title, border_hex) in enumerate(panel_specs):
        ax = fig.add_subplot(gs[0, col])
        rgb = frames[min(st, max_frame_idx)]
        ax.imshow(rgb)
        ax.set_title(title, fontsize=10.5, fontweight="bold" if border_hex in ("#e74c3c", "#f1c40f") else "normal")
        ax.set_xticks([])
        ax.set_yticks([])
        if border_hex is not None:
            for spine in ax.spines.values():
                spine.set_edgecolor(border_hex)
                spine.set_linewidth(5.0)
        else:
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
                spine.set_linewidth(1.2)

    ax_txt = fig.add_subplot(gs[1, :])
    ax_txt.axis("off")

    failure_type = str(decision.get("failure_type", "N/A"))
    reasoning = str(decision.get("reasoning_summary", "N/A"))
    cf_think = str(decision.get("counterfactual_think", "N/A"))
    valid_flag = decision.get("_validation", {})

    wrapped_reason = "\n".join(textwrap.wrap(f"Reasoning Summary: {reasoning}", width=148))
    wrapped_think = "\n".join(textwrap.wrap(f"Counterfactual Think: {cf_think}", width=148))

    ptok = usage.get("prompt_tokens", "?")
    ctok = usage.get("completion_tokens", "?")
    ttok = usage.get("total_tokens", "?")
    header_line = (
        f"is_reversible={is_rev}  |  failure_type={failure_type}  |  t_target={t_target}  "
        f"(t_stall={t_stall}, t_now={t_now})  |  tokens: prompt={ptok}, completion={ctok}, total={ttok}  |  "
        f"latency={latency_sec:.2f}s  |  valid={valid_flag.get('all_valid', '?')}"
    )
    full_text = f"{header_line}\n\n{wrapped_reason}\n\n{wrapped_think}"

    box = patches.FancyBboxPatch(
        (0.005, 0.04),
        0.99,
        0.92,
        boxstyle="round,pad=0.015",
        linewidth=1.5,
        edgecolor="#bbbbbb",
        facecolor="#f8f9fa",
        transform=ax_txt.transAxes,
    )
    ax_txt.add_patch(box)
    ax_txt.text(
        0.018,
        0.90,
        full_text,
        transform=ax_txt.transAxes,
        fontsize=9.6,
        va="top",
        ha="left",
        family="monospace",
        color="#111111",
    )

    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


class CausalRouter:
    """Online VLM API Causal Router with strict archival of prompts, exact sent images, and raw responses."""

    def __init__(
        self,
        api_config_path: Path,
        model_override: Optional[str] = None,
        max_tokens: int = 10240,
        temperature: float = 0.0,
        timeout_s: int = 180,
        max_retries: int = 3,
    ) -> None:
        if int(max_tokens) < 8192:
            raise ValueError(f"max_tokens must be >= 8192 to prevent reasoning truncation, got {max_tokens}")
        with open(api_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        prov_name = cfg.get("default_provider") or next(iter(cfg["providers"].keys()))
        prov = cfg["providers"][prov_name]
        self.provider_name = prov_name
        self.base_url = str(prov["base_url"]).rstrip("/")
        self.api_key = str(prov["api_key"])
        self.model = str(model_override or prov["model"])
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout_s = int(timeout_s)
        self.max_retries = int(max_retries)

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        watermarked_images: Sequence[np.ndarray],
        jpeg_quality: int = 88,
    ) -> Tuple[Dict[str, Any], float]:
        content_blocks: List[Dict[str, Any]] = []
        for img in watermarked_images:
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=jpeg_quality)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content_blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        content_blocks.append({"type": "text", "text": user_prompt})

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content_blocks},
            ],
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
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                with requests.post(
                    endpoint,
                    headers=headers,
                    json=payload,
                    timeout=(20, self.timeout_s),
                    stream=True,
                ) as resp:
                    check_model_response(resp)

                    reasoning_parts: List[str] = []
                    content_parts: List[str] = []
                    finish_reason: Optional[str] = None
                    usage: Dict[str, Any] = {}
                    resp_id = None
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
                            raise RuntimeError(f"Model gateway stream error: {str(chunk['error'])[:200]}")
                        if resp_id is None and chunk.get("id"):
                            resp_id = chunk.get("id")
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if choices:
                            c0 = choices[0]
                            if c0.get("finish_reason"):
                                finish_reason = c0["finish_reason"]
                            delta = c0.get("delta") or {}
                            if delta.get("reasoning_content"):
                                reasoning_parts.append(str(delta["reasoning_content"]))
                            if delta.get("content"):
                                content_parts.append(str(delta["content"]))

                if not saw_sse_data or (not content_parts and not reasoning_parts and finish_reason is None):
                    raise RuntimeError("Empty or non-SSE 200 response from model gateway")

                latency = time.perf_counter() - t0
                assembled = {
                    "id": resp_id,
                    "model": self.model,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": finish_reason,
                            "message": {
                                "role": "assistant",
                                "content": "".join(content_parts),
                                "reasoning_content": "".join(reasoning_parts) or None,
                            },
                        }
                    ],
                    "usage": usage,
                }
                return assembled, latency
            except Exception as exc:
                if (
                    isinstance(exc, requests.HTTPError)
                    and exc.response is not None
                    and 400 <= exc.response.status_code < 500
                    and exc.response.status_code != 429
                ):
                    raise
                last_err = exc
                retry_after = float(getattr(exc, "retry_after_s", 0.0) or 0.0)
                if retry_after > 300.0:
                    raise RuntimeError(f"VLM gateway retry_after_s={retry_after:.0f}s exceeds 300s cap") from exc
                wait = min(300.0, max(retry_after, min(15.0, 2.5 * attempt)))
                print(
                    f"  [API retry {attempt}/{self.max_retries}] model={self.model} err={exc} (sleep {wait:.1f}s)",
                    flush=True,
                )
                if attempt < self.max_retries:
                    time.sleep(wait)
        raise RuntimeError(f"VLM API failed after {self.max_retries} attempts: {last_err}")

    def route_episode(self, ep_dir: Path, out_dir: Path) -> Dict[str, Any]:
        """Run full VLM Causal Routing on one failed episode and archive all artifacts cleanly."""
        ep_dir = Path(ep_dir).resolve()
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        img_dir = out_dir / "input_images"
        img_dir.mkdir(parents=True, exist_ok=True)

        trace = torch.load(ep_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
        video_path = ep_dir / "full_video.mp4"
        first_trig = trace.get("first_trigger") or {}

        task_name = str(trace["task_name"])
        seed = int(trace["seed"])
        instruction = str(trace["instruction"])
        total_steps = int(trace["total_steps"])
        t_stall = int(first_trig["t_stall"]) if first_trig.get("t_stall") is not None else (total_steps // 3)
        t_now = int(first_trig["t_now"]) if first_trig.get("t_now") is not None else (total_steps // 2)
        trigger_reason = str(first_trig.get("reason", "unknown"))

        sampled_steps = select_router_frame_steps(total_steps=total_steps, t_stall=t_stall, t_now=t_now)
        raw_frames = load_video_frames(video_path, sampled_steps)
        sampled_steps = sorted(raw_frames.keys())

        watermarked_imgs: List[np.ndarray] = []
        saved_image_files: List[str] = []
        for idx, st in enumerate(sampled_steps):
            wm = render_watermarked_frame(
                raw_frames[st],
                step=st,
                t_stall=t_stall,
                t_now=t_now,
                total_steps=total_steps,
            )
            watermarked_imgs.append(wm)
            fname = f"frame_{idx:02d}_step{st:04d}.jpg"
            # Save the EXACT JPEG bytes that are sent to VLM API
            Image.fromarray(wm).save(img_dir / fname, format="JPEG", quality=88)
            saved_image_files.append(str(img_dir / fname))

        save_input_grid(watermarked_imgs, out_dir / "input_grid.png")

        user_prompt = build_user_prompt(
            task_name=task_name,
            seed=seed,
            instruction=instruction,
            total_steps=total_steps,
            t_stall=t_stall,
            t_now=t_now,
            trigger_reason=trigger_reason,
            chunk_steps=trace["chunk_steps"],
            chunk_prog=trace["chunk_progress"],
            chunk_delta=trace["chunk_delta_progress"],
            sampled_steps=sampled_steps,
        )

        # Save verbatim prompts
        (out_dir / "prompt_system.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
        (out_dir / "prompt_user.txt").write_text(user_prompt, encoding="utf-8")

        # Call VLM API
        raw_resp, latency_sec = self._call_api(SYSTEM_PROMPT, user_prompt, watermarked_imgs, jpeg_quality=88)
        choice = (raw_resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        reasoning_content = msg.get("reasoning_content")
        usage = raw_resp.get("usage") or {}
        finish_reason = choice.get("finish_reason")

        raw_archive = {
            "provider": self.provider_name,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "latency_sec": round(latency_sec, 3),
            "finish_reason": finish_reason,
            "usage": usage,
            "sampled_steps": sampled_steps,
            "input_images": saved_image_files,
            "reasoning_content": reasoning_content,
            "content": content,
            "raw_api_json": raw_resp,
        }
        (out_dir / "raw_api_response.json").write_text(
            json.dumps(raw_archive, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        parsed, parse_status = extract_json_object(content)
        if parsed is None:
            parsed = {
                "is_reversible": None,
                "failure_type": "parse_error",
                "t_target": None,
                "reasoning_summary": f"JSON parse failed ({parse_status})",
                "counterfactual_think": "",
            }

        # Strict schema & grounding validation
        is_rev = parsed.get("is_reversible")
        t_tgt = parsed.get("t_target")
        in_sampled = isinstance(t_tgt, int) and (t_tgt in sampled_steps)
        causal_ok = (
            (is_rev is True and t_tgt == t_now)
            or (is_rev is False and isinstance(t_tgt, int) and 0 <= t_tgt < t_now)
        )
        req_keys_ok = all(
            k in parsed and parsed[k] is not None and str(parsed[k]).strip() != ""
            for k in ("is_reversible", "failure_type", "t_target", "reasoning_summary", "counterfactual_think")
        )
        validation = {
            "parse_status": parse_status,
            "finish_reason": finish_reason,
            "req_keys_ok": bool(req_keys_ok),
            "t_target_in_sampled_frames": bool(in_sampled),
            "causal_constraint_ok": bool(causal_ok),
            "all_valid": bool(parse_status == "ok" and req_keys_ok and causal_ok),
        }
        decision_record = {
            "episode_name": ep_dir.name,
            "task_name": task_name,
            "seed": seed,
            "model": self.model,
            "t_stall": t_stall,
            "t_now": t_now,
            "total_steps": total_steps,
            "sampled_steps": sampled_steps,
            "is_reversible": is_rev,
            "failure_type": parsed.get("failure_type"),
            "t_target": t_tgt,
            "reasoning_summary": parsed.get("reasoning_summary"),
            "counterfactual_think": parsed.get("counterfactual_think"),
            "usage": usage,
            "latency_sec": round(latency_sec, 3),
            "_validation": validation,
        }
        (out_dir / "parsed_decision.json").write_text(
            json.dumps(decision_record, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Render human visual inspection board
        save_router_inspect_board(
            save_path=out_dir / "router_inspect.png",
            video_path=video_path,
            ep_name=ep_dir.name,
            seed=seed,
            model_name=self.model,
            t_stall=t_stall,
            t_now=t_now,
            total_steps=total_steps,
            decision=decision_record,
            usage=usage,
            latency_sec=latency_sec,
        )
        return decision_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 2A VLM Causal Router on failed RoboTwin episodes")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument(
        "--rollout-dir",
        type=str,
        default=str(ETUDE_ROOT / "outputs/step1_hanging_mug_10ep"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ETUDE_ROOT / "outputs/step2a_causal_router_hanging_mug"),
    )
    parser.add_argument("--model", type=str, default="qwen-flash")
    parser.add_argument("--max-tokens", type=int, default=10240)
    parser.add_argument("--episodes", nargs="+", default=None, help="Optional subset of episode directory names")
    args = parser.parse_args()

    root = Path(args.etude_root).resolve()
    rollout_dir = Path(args.rollout_dir).resolve()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summary = json.loads((rollout_dir / "summary.json").read_text(encoding="utf-8"))
    fail_dirs: List[Path] = []
    for ep in summary["episodes"]:
        if not ep["success"]:
            name = Path(ep["paths"]["episode_dir"]).name
            if args.episodes is None or name in args.episodes:
                fail_dirs.append(rollout_dir / name)

    router = CausalRouter(
        api_config_path=root / "configs/api.yaml",
        model_override=args.model,
        max_tokens=args.max_tokens,
    )
    print(f"[CausalRouter] model={router.model} | max_tokens={router.max_tokens} | episodes={len(fail_dirs)}", flush=True)

    results: List[Dict[str, Any]] = []
    for i, ep_dir in enumerate(fail_dirs, 1):
        print(f"\n[{i}/{len(fail_dirs)}] Routing {ep_dir.name} with {router.model}...", flush=True)
        rec = router.route_episode(ep_dir=ep_dir, out_dir=out_root / ep_dir.name)
        results.append(rec)
        u = rec.get("usage") or {}
        print(
            f"  -> rev={rec['is_reversible']} | t_target={rec['t_target']} (t_stall={rec['t_stall']}, t_now={rec['t_now']}) | "
            f"type={rec['failure_type']} | tokens={u.get('prompt_tokens')}+{u.get('completion_tokens')} | "
            f"time={rec['latency_sec']:.2f}s | valid={rec['_validation']['all_valid']}",
            flush=True,
        )
        print(f"  -> think: {rec['counterfactual_think']}", flush=True)

    summary_out = {
        "model": router.model,
        "max_tokens": router.max_tokens,
        "num_routed": len(results),
        "num_valid": sum(1 for r in results if r["_validation"]["all_valid"]),
        "num_reversible": sum(1 for r in results if r["is_reversible"] is True),
        "num_irreversible": sum(1 for r in results if r["is_reversible"] is False),
        "episodes": results,
    }
    (out_root / "router_summary.json").write_text(
        json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[CausalRouter] Done! Summary saved to {out_root / 'router_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
