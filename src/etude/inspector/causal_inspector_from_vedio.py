"""Image-only causal Inspector with four chronological visual reviews."""

from __future__ import annotations

from bisect import bisect_right
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .causal_inspector_vedio import (
    CausalInspectorHarness,
    SYSTEM_PROMPT,
    _read_diagnosis_path,
    _save_frame_sheet,
    main,
)
from .trajectory_db import TrajectoryDatabase, render_step_watermark


SEGMENT_IDS = ("segment_1", "segment_2", "segment_3", "segment_4")
FRAMES_PER_SEGMENT = 16

VISUAL_PROMPT = """Review the four labeled frame sheets in chronological order. Write one separate assessment for each segment, covering that segment from its first to its last labeled step. Describe the initial state, important changes, and the visible outcome. Cite steps for changes in grasp, support, contact, or object position. Use the frames near both ends of each segment to connect it to its neighbors.

Describe a placement or grasp as successful only when the visible relationship persists after the end effector withdraws or the intended supporting motion begins. Apparent overlap in one view is insufficient evidence of support. Report the before and after observations and state where occlusion or sparse sampling leaves the outcome uncertain.

Submit coarse candidate_windows for the visible changes that may explain the failure. For each candidate, give a step interval and the visible evidence that makes it worth a closer look. Include earlier plausible failures as well as later changes if both warrant inspection. A candidate may cross a segment boundary. Leave the list empty if the sheets give no usable lead. Save precise cause localization and action checks for the next stage."""

VISUAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "submit_visual_review",
            "description": "Submit the four segment assessments and coarse windows for targeted follow-up.",
            "parameters": {
                "type": "object",
                "properties": {
                    **{
                        segment: {"type": "string", "description": f"Chronological visual assessment of {segment}."}
                        for segment in SEGMENT_IDS
                    },
                    "candidate_windows": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start_step": {"type": "integer"},
                                "end_step": {"type": "integer"},
                                "reason": {"type": "string", "description": "Visible change or uncertainty worth checking."},
                            },
                            "required": ["start_step", "end_step", "reason"],
                        },
                    },
                },
                "required": [*SEGMENT_IDS, "candidate_windows"],
            },
        },
    },
]

IMAGE_DIAGNOSIS_PROMPT = (
    SYSTEM_PROMPT.replace("footage", "frame sequence")
    .replace("watch the entire attached head-camera video", "review all four attached frame sheets")
    .replace("using the video, ProgressHead curve", "using the frame sheets, ProgressHead curve")
    .replace(
        "Start with the visual observations submitted before action data was available.",
        "Use the four visual assessments and candidate_windows to guide the first targeted checks. "
        "Start with the earliest plausible unresolved change. If the sampled frames support competing "
        "interpretations, query the intervening frames that could distinguish them before continuing the timeline analysis.",
    )
)


def _segment_edges(db: TrajectoryDatabase) -> List[int]:
    end = db.max_causal_frame
    boundaries = sorted({0, end, *(int(s) for s in db._trace["chunk_steps"] if 0 <= int(s) <= end)})
    if db.t_stall is None or len(boundaries) < 5:
        return np.linspace(0, end, 5).round().astype(int).tolist()

    anchor = bisect_right(boundaries, min(db.t_stall, end)) - 1
    # Keep three interior cuts when the stall is close to either end.
    first = min(max(1, anchor - 3), len(boundaries) - 4)
    second = min(max(first + 1, anchor - 1), len(boundaries) - 3)
    third = min(max(second + 1, anchor + 1), len(boundaries) - 2)
    return [0, boundaries[first], boundaries[second], boundaries[third], end]


class ImageCausalInspectorHarness(CausalInspectorHarness):
    default_model = "deepseek-flash"
    protocol = "native_openai_tools_four_image_segments_stream"
    system_prompt = IMAGE_DIAGNOSIS_PROMPT
    visual_system_prompt = VISUAL_PROMPT
    visual_review_tools = VISUAL_TOOLS
    visual_review_instruction = "Use the labeled image samples within each interval to describe the visible sequence."

    def _initial_evidence(
        self, db: TrajectoryDatabase, out_dir: Path, img_dir: Path,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], None]:
        edges = _segment_edges(db)
        segments = list(zip(SEGMENT_IDS, edges[:-1], edges[1:]))
        steps_by_segment = {
            name: sorted(set(np.linspace(start, end, min(FRAMES_PER_SEGMENT, end - start + 1)).round().astype(int).tolist()))
            for name, start, end in segments
        }
        rgb_by_step = db._decode_frames_causal(sorted({step for steps in steps_by_segment.values() for step in steps}))
        sheets = []
        media = []
        for name, start, end in segments:
            steps = steps_by_segment[name]
            frames = [(step, render_step_watermark(rgb_by_step[step], step, db.t_stall, db.t_now)) for step in steps]
            image_path = img_dir / f"turn0_{name}.jpg"
            sheets.append({"window": name, "range": [start, end], "frames": steps, "sheet": image_path.name})
            media.extend([
                {"type": "text", "text": f"{name} covers steps {start}–{end}. Samples in reading order: {steps}."},
                _save_frame_sheet(frames, image_path),
            ])
        return sheets, media, None

    def _read_visual_review(
        self, raw: Any, sheets: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        review = _read_diagnosis_path(raw)
        assessments = [review.get(sheet["window"]) for sheet in sheets]
        if any(not isinstance(text, str) or not text.strip() for text in assessments):
            return None

        candidates = review.get("candidate_windows")
        if isinstance(candidates, str):
            try:
                candidates = json.loads(candidates)
            except json.JSONDecodeError:
                return None
        if not isinstance(candidates, list):
            return None
        candidate_windows = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                return None
            start, end, reason = candidate.get("start_step"), candidate.get("end_step"), candidate.get("reason")
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= sheets[-1]["range"][1]:
                return None
            if not isinstance(reason, str) or not reason.strip():
                return None
            candidate_windows.append({"start_step": start, "end_step": end, "reason": reason.strip()})
        return {
            "window_reviews": [
                {"window": sheet["window"], "range": sheet["range"], "assessment": assessment.strip()}
                for sheet, assessment in zip(sheets, assessments)
            ],
            "candidate_windows": sorted(candidate_windows, key=lambda candidate: (candidate["start_step"], candidate["end_step"])),
        }


if __name__ == "__main__":
    raise SystemExit(main(ImageCausalInspectorHarness))
