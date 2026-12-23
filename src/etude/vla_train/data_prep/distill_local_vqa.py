"""Offline local self-distillation of physical/spatial manipulation VQA pairs using uncorrupted Qwen3-VL-4B-Instruct.

Generates 3k–5k concise visual-physical Q&A samples directly from RoboTwin 3-camera simulation frames
(zero external dataset downloads, 100% task-agnostic, runs purely on local GPU). Used to wake up
the untied `lm_head` + VLM LoRA in Stage 3.1 and keep general language grounding alive in Stage 3.2.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from etude.vla_train.just_causal.common.tokens import DEFAULT_IMAGE_BUCKETS, resize_rgb_to_bucket

ETUDE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_TEACHER_VLM = ETUDE_ROOT / "checkpoints/vlm/Qwen3-VL-4B-Instruct"

# Diverse, 100% task-agnostic physical-grounding prompts matching tabletop bimanual manipulation scenes
VQA_PROMPT_TEMPLATES: Tuple[str, ...] = (
    (
        "You are observing a dual-arm tabletop robot from three views (head camera, left wrist, right wrist). "
        "Task: {instruction}. In 1–2 concise sentences, describe the current positions and orientations of the "
        "visible objects and both robot grippers."
    ),
    (
        "Look closely at the three robot camera views for the task '{instruction}'. "
        "Which arm is currently closer to the active object, is its gripper open or closed, and is any object "
        "currently being held? Answer concisely in 1–2 sentences."
    ),
    (
        "Examine the contact and alignment between the robot grippers and tabletop objects in these three views "
        "(task: {instruction}). Is there any misalignment, tilt, or collision risk visible right now, or does the "
        "scene look stable? Answer concisely in 1–2 sentences."
    ),
    (
        "Describe the spatial relationship between the target object(s) and destination fixture or support surface "
        "shown across the three views (task: {instruction}). Keep the answer factual and concise (1–2 sentences)."
    ),
    (
        "Based on the current visual state in these three camera views for '{instruction}', what physical sub-step "
        "appears to be underway right now, and what should the robot attend to next? Answer in 1–2 concise sentences."
    ),
)


def _sample_frames_from_dataset_manifest(
    dataset_manifest_path: Path,
    num_samples: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sample diverse frames uniformly across episodes in a built causal dataset manifest."""
    rng = random.Random(int(seed))
    manifest = json.loads(Path(dataset_manifest_path).read_text(encoding="utf-8"))
    episodes = manifest.get("episodes") or []
    if not episodes:
        raise ValueError(f"No episodes found in {dataset_manifest_path}")

    candidates: List[Tuple[Dict[str, Any], int]] = []
    for ep in episodes:
        n_frames = int(ep["num_frames"])
        if n_frames <= 0:
            continue
        # Sample up to 16 evenly spaced frames per episode as pool
        k = min(16, n_frames)
        idxs = np.linspace(0, n_frames - 1, num=k, dtype=int).tolist()
        for fi in sorted(set(idxs)):
            candidates.append((ep, int(fi)))

    rng.shuffle(candidates)
    chosen = candidates[: min(int(num_samples), len(candidates))]
    while len(chosen) < int(num_samples) and candidates:
        chosen.append(rng.choice(candidates))

    specs: List[Dict[str, Any]] = []
    for i, (ep, fi) in enumerate(chosen):
        prompt_tpl = VQA_PROMPT_TEMPLATES[i % len(VQA_PROMPT_TEMPLATES)]
        specs.append(
            {
                "sample_id": i,
                "episode_id": ep["episode_id"],
                "episode_pt": ep["episode_pt"],
                "frame_idx": fi,
                "task_name": ep["task_name"],
                "instruction": ep["instruction"],
                "source": ep["source"],
                "question": prompt_tpl.format(instruction=ep["instruction"]),
            }
        )
    return specs


def _load_three_views_pil(
    ep_cache: Dict[str, Dict[str, Any]],
    ep_pt_path: str,
    frame_idx: int,
) -> List[Image.Image]:
    if ep_pt_path not in ep_cache:
        if len(ep_cache) >= 8:
            ep_cache.pop(next(iter(ep_cache)))
        ep_cache[ep_pt_path] = torch.load(ep_pt_path, map_location="cpu", weights_only=False)
    ep = ep_cache[ep_pt_path]
    fi = min(max(0, int(frame_idx)), int(ep["head_rgb"].shape[0]) - 1)
    return [
        resize_rgb_to_bucket(ep["head_rgb"][fi], DEFAULT_IMAGE_BUCKETS),
        resize_rgb_to_bucket(ep["left_rgb"][fi], DEFAULT_IMAGE_BUCKETS),
        resize_rgb_to_bucket(ep["right_rgb"][fi], DEFAULT_IMAGE_BUCKETS),
    ]


@torch.inference_mode()
def distill_local_vqa(
    *,
    dataset_manifest_path: Path,
    output_jsonl: Path,
    teacher_vlm_dir: Path = DEFAULT_TEACHER_VLM,
    num_samples: int = 3500,
    batch_size: int = 16,
    max_new_tokens: int = 96,
    device: str = "cuda:0",
    seed: int = 42,
    attn_implementation: str = "sdpa",
) -> Path:
    output_jsonl = Path(output_jsonl).resolve()
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    specs = _sample_frames_from_dataset_manifest(dataset_manifest_path, num_samples=num_samples, seed=seed)
    # Sort by episode_pt to maximize cache hits when reading frames
    specs.sort(key=lambda x: (x["episode_pt"], x["frame_idx"]))

    print(
        f"[DistillVQA] Loading clean teacher VLM from {teacher_vlm_dir} on {device} (samples={len(specs)}, bs={batch_size})...",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(str(teacher_vlm_dir))
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(teacher_vlm_dir),
        dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    ).to(device).eval()

    ep_cache: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()
    written = 0

    tmp_jsonl = output_jsonl.with_suffix(".jsonl.tmp")
    with open(tmp_jsonl, "w", encoding="utf-8") as fout:
        for start in range(0, len(specs), int(batch_size)):
            batch_specs = specs[start : start + int(batch_size)]
            messages: List[List[Dict[str, Any]]] = []
            for sp in batch_specs:
                imgs = _load_three_views_pil(ep_cache, sp["episode_pt"], sp["frame_idx"])
                content = [{"type": "image", "image": im} for im in imgs]
                content.append({"type": "text", "text": sp["question"]})
                messages.append([{"role": "user", "content": content}])

            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                padding=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)
            prompt_len = int(inputs["input_ids"].shape[1])

            gen_ids = model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                use_cache=True,
            )
            new_tokens = gen_ids[:, prompt_len:]
            answers = processor.batch_decode(new_tokens, skip_special_tokens=True)

            for sp, ans in zip(batch_specs, answers):
                clean_ans = " ".join((ans or "").strip().split())
                if len(clean_ans.split()) < 5:
                    continue
                rec = {
                    "episode_id": sp["episode_id"],
                    "episode_pt": sp["episode_pt"],
                    "frame_idx": sp["frame_idx"],
                    "task_name": sp["task_name"],
                    "instruction": sp["instruction"],
                    "question": sp["question"],
                    "answer": clean_ans,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1

            if (start // int(batch_size)) % 20 == 0 or start + int(batch_size) >= len(specs):
                elapsed = time.perf_counter() - t0
                rate = written / max(elapsed, 0.1)
                print(
                    f"  [DistillVQA] progress={min(start + int(batch_size), len(specs))}/{len(specs)} "
                    f"| written={written} | {rate:.1f} samples/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    tmp_jsonl.replace(output_jsonl)
    print(f"[DistillVQA DONE] Wrote {written} local VQA pairs -> {output_jsonl}", flush=True)
    return output_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline self-distillation of RoboTwin VQA using local Qwen3-VL-4B-Instruct.")
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--teacher-vlm", type=Path, default=DEFAULT_TEACHER_VLM)
    parser.add_argument("--num-samples", type=int, default=3500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    args = parser.parse_args()

    distill_local_vqa(
        dataset_manifest_path=args.dataset_manifest,
        output_jsonl=args.output_jsonl,
        teacher_vlm_dir=args.teacher_vlm,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        seed=args.seed,
        attn_implementation=args.attn_impl,
    )


if __name__ == "__main__":
    main()
