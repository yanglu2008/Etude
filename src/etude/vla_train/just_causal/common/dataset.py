"""Unified dataset, weighted sampling, and right-padded multimodal collators for all just_causal variants."""

from __future__ import annotations

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from .tokens import (
    ACTION_START_TOKEN_ID,
    DEFAULT_COT_PROMPT,
    IGNORE_INDEX,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    format_vla_prompt,
    strip_think_tags,
)


class _LRUEpisodeCache:
    """Per-dataset (and optionally shared) episode `.pt` cache with optional parallel preload into RAM.

    When preloaded in the parent process before DataLoader `fork()`, Linux copy-on-write shares one
    read-only RAM copy across all DataLoader workers, eliminating disk I/O thrashing (~3000x faster).
    """

    def __init__(self, max_items: int = 256) -> None:
        self.max_items = max(1, int(max_items))
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _load_compact(self, path: str) -> Dict[str, Any]:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        # Keep only tensors/fields needed during training to stay memory-efficient
        keep = ("head_rgb", "left_rgb", "right_rgb", "action_vlact", "action_robotwin", "think_variants", "think_sentence")
        return {k: raw[k] for k in keep if k in raw}

    def preload(self, paths: Iterable[str], max_workers: int = 8) -> int:
        unique_missing = [p for p in dict.fromkeys(str(x) for x in paths) if p not in self._cache]
        if not unique_missing:
            return 0
        if len(self._cache) + len(unique_missing) > self.max_items:
            self.max_items = len(self._cache) + len(unique_missing)
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            loaded = list(pool.map(self._load_compact, unique_missing))
        for p, data in zip(unique_missing, loaded):
            self._cache[p] = data
        return len(unique_missing)

    def get(self, path: str) -> Dict[str, Any]:
        if path in self._cache:
            # Avoid mutating OrderedDict when preloaded completely so CoW pages stay shared across forked workers
            if len(self._cache) < self.max_items:
                return self._cache[path]
            self._cache.move_to_end(path)
            return self._cache[path]
        data = self._load_compact(path)
        self._cache[path] = data
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return data


class CausalVLADataset(Dataset):
    """Unified frame-level dataset shared identically across:
      - `mode="pure_distillation"` (all frames -> action-only)
      - `mode="single_step_think"` (rescue `[0, trigger_window)` -> `think_trigger`; rest -> `action`)
      - `mode="persistent_think"`  (rescue `[0, trigger_window)` -> `think_trigger`;
                                    `[trigger_window, total_think_steps)` -> `think_persist` with masked NTP;
                                    rest -> `action`)
    """

    def __init__(
        self,
        manifest_path: Path,
        split: str = "train",
        mode: str = "persistent_think",
        action_horizon: int = 32,
        trigger_window: int = 16,
        persist_extra_chunks: int = 3,
        use_descriptive_think: bool = False,
        cot_prompt: str = DEFAULT_COT_PROMPT,
        cache_size: int = 256,
        preload: bool = False,
        shared_cache: Optional[_LRUEpisodeCache] = None,
        dedup_rescue_motion_thresh: float = 0.0,
        dedup_rescue_grip_thresh: float = 0.08,
    ) -> None:
        super().__init__()
        if mode not in ("pure_distillation", "single_step_think", "persistent_think"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.manifest_path = Path(manifest_path).resolve()
        self.split = str(split)
        self.mode = str(mode)
        self.action_horizon = int(action_horizon)
        self.trigger_window = int(trigger_window)
        self.persist_extra_chunks = int(persist_extra_chunks)
        self.total_think_steps = (1 + self.persist_extra_chunks) * self.action_horizon
        self.use_descriptive_think = bool(use_descriptive_think)
        self.cot_prompt = str(cot_prompt)
        self.dedup_rescue_motion_thresh = float(dedup_rescue_motion_thresh)
        self.dedup_rescue_grip_thresh = float(dedup_rescue_grip_thresh)
        self._cache = shared_cache if shared_cache is not None else _LRUEpisodeCache(max_items=cache_size)

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.episodes: List[Dict[str, Any]] = [
            ep for ep in manifest.get("episodes", [])
            if (self.split == "all" or ep.get("split") == self.split)
        ]
        if preload and self.episodes and len(self.episodes) <= int(cache_size):
            self._cache.preload(ep["episode_pt"] for ep in self.episodes)

        # Build flat frame index: each entry carries exact supervision type & elapsed step offset.
        # Optional task-agnostic dead-air compression on rescue episodes aligns RUA motion cadence
        # with Base VLA without modifying any upstream `.pt` files.
        self.ep_think_variants: List[List[str]] = []
        self.ep_frame_maps: List[Optional[np.ndarray]] = []
        self.index: List[Dict[str, Any]] = []
        for ep_idx, ep in enumerate(self.episodes):
            raw_n_frames = int(ep["num_frames"])
            is_rescue = bool(ep.get("is_rescue", False))
            frame_map: Optional[np.ndarray] = None
            if is_rescue and self.dedup_rescue_motion_thresh > 0.0 and raw_n_frames >= 4:
                ep_data = self._cache.get(ep["episode_pt"])
                acts_vl = np.asarray(ep_data["action_vlact"], dtype=np.float32)
                keep = [0]
                for fi in range(1, len(acts_vl)):
                    prev_i = keep[-1]
                    arm_d = float(np.linalg.norm(acts_vl[fi, :12] - acts_vl[prev_i, :12]))
                    grip_d = float(np.max(np.abs(acts_vl[fi, 12:] - acts_vl[prev_i, 12:])))
                    if arm_d >= self.dedup_rescue_motion_thresh or grip_d >= self.dedup_rescue_grip_thresh or fi == len(acts_vl) - 1:
                        keep.append(fi)
                frame_map = np.asarray(keep, dtype=np.int64)
                n_frames = int(frame_map.shape[0])
            else:
                n_frames = raw_n_frames
            self.ep_frame_maps.append(frame_map)
            think_variants_inner: List[str] = []
            if is_rescue:
                if self.use_descriptive_think and ep.get("descriptive_think"):
                    inner = strip_think_tags(ep["descriptive_think"])
                    if inner:
                        think_variants_inner = [inner]
                else:
                    raw_variants = ep.get("think_variants")
                    if isinstance(raw_variants, list):
                        for rv in raw_variants:
                            inner = strip_think_tags(rv)
                            if inner:
                                think_variants_inner.append(inner)
                    if not think_variants_inner and ep.get("think_sentence"):
                        inner = strip_think_tags(ep["think_sentence"])
                        if inner:
                            think_variants_inner = [inner]
            self.ep_think_variants.append(think_variants_inner)
            if n_frames < 2:
                continue

            has_think = is_rescue and bool(think_variants_inner)
            for t in range(n_frames - 1):
                if self.mode == "pure_distillation" or (not has_think):
                    s_type = "action"
                    is_thinking = 0.0
                    elapsed_steps = 0.0
                elif self.mode == "single_step_think":
                    if t < self.trigger_window:
                        s_type = "think_trigger"
                        is_thinking = 1.0
                        elapsed_steps = 0.0
                    else:
                        s_type = "action"
                        is_thinking = 0.0
                        elapsed_steps = 0.0
                else:  # persistent_think: trigger [0, W) + persist [W, (1 + persist_extra_chunks) * H)
                    if t < self.trigger_window:
                        s_type = "think_trigger"
                        is_thinking = 1.0
                        elapsed_steps = float(t)
                    elif t < self.total_think_steps:
                        s_type = "think_persist"
                        is_thinking = 1.0
                        elapsed_steps = float(t)
                    else:
                        s_type = "action"
                        is_thinking = 0.0
                        elapsed_steps = 0.0

                self.index.append(
                    {
                        "ep_idx": ep_idx,
                        "frame_idx": t,
                        "is_rescue": is_rescue,
                        "sample_type": s_type,
                        "is_thinking": is_thinking,
                        "elapsed_steps": elapsed_steps,
                    }
                )

    def __len__(self) -> int:
        return len(self.index)

    def stats(self) -> Dict[str, int]:
        counts = {"total": len(self.index), "action": 0, "think_trigger": 0, "think_persist": 0, "rescue_frames": 0, "base_frames": 0}
        for row in self.index:
            counts[row["sample_type"]] += 1
            if row["is_rescue"]:
                counts["rescue_frames"] += 1
            else:
                counts["base_frames"] += 1
        return counts

    def build_weighted_sampler(
        self,
        *,
        trigger_ratio: float = 0.18,
        persist_ratio: float = 0.22,
        rescue_action_ratio: float = 0.50,
        task_balanced: bool = False,
        num_samples: Optional[int] = None,
    ) -> WeightedRandomSampler:
        """Build a balanced sampler preventing sparse `<think>` frames from collapsing to 100% `<|action_start|>`.

        When `task_balanced=True`, every bucket's mass (`think_trigger`, `think_persist`,
        `rescue_action`, `base_action`) is further divided equally across all tasks present in that
        bucket, preventing tasks with fewer Base VLA successes from suffering catastrophic forgetting.
        """
        n = len(self.index)
        if n == 0:
            raise ValueError("Cannot build sampler on empty dataset.")

        groups: Dict[str, List[int]] = {
            "think_trigger": [],
            "think_persist": [],
            "rescue_action": [],
            "base_action": [],
        }
        for i, row in enumerate(self.index):
            st = row["sample_type"]
            if st in ("think_trigger", "think_persist"):
                groups[st].append(i)
            elif row["is_rescue"]:
                groups["rescue_action"].append(i)
            else:
                groups["base_action"].append(i)

        # Target mass per non-empty bucket
        masses: Dict[str, float] = {}
        if groups["think_trigger"]:
            masses["think_trigger"] = float(trigger_ratio)
        if groups["think_persist"]:
            masses["think_persist"] = float(persist_ratio)
        rem = max(0.05, 1.0 - sum(masses.values()))
        if groups["rescue_action"] and groups["base_action"]:
            masses["rescue_action"] = rem * float(rescue_action_ratio)
            masses["base_action"] = rem * (1.0 - float(rescue_action_ratio))
        elif groups["rescue_action"]:
            masses["rescue_action"] = rem
        elif groups["base_action"]:
            masses["base_action"] = rem

        weights = np.zeros(n, dtype=np.float64)
        for key, idxs in groups.items():
            if not idxs or key not in masses:
                continue
            if not task_balanced:
                weights[idxs] = masses[key] / float(len(idxs))
            else:
                by_task: Dict[str, List[int]] = {}
                for gi in idxs:
                    tname = str(self.episodes[self.index[gi]["ep_idx"]].get("task_name", ""))
                    by_task.setdefault(tname, []).append(gi)
                per_task_mass = masses[key] / float(max(len(by_task), 1))
                for t_idxs in by_task.values():
                    weights[t_idxs] = per_task_mass / float(len(t_idxs))

        total_w = float(weights.sum())
        if total_w <= 0.0:
            weights[:] = 1.0 / n
        else:
            weights /= total_w

        return WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=int(num_samples or n),
            replacement=True,
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        meta = self.index[idx]
        ep_idx = int(meta["ep_idx"])
        ep_meta = self.episodes[ep_idx]
        ep_data = self._cache.get(ep_meta["episode_pt"])
        t = int(meta["frame_idx"])
        frame_map = self.ep_frame_maps[ep_idx]

        # Extract action chunk [t : t + action_horizon] in VLAct wrap/binary space, clamping tail to final action
        acts_all = ep_data["action_vlact"]  # (N_raw, 14) float32
        if frame_map is not None:
            raw_t = int(frame_map[t])
            n_eff = int(frame_map.shape[0])
            eff_idxs = np.minimum(np.arange(t, t + self.action_horizon, dtype=np.int64), n_eff - 1)
            raw_idxs = frame_map[eff_idxs]
        else:
            raw_t = t
            n_act = int(acts_all.shape[0])
            raw_idxs = np.minimum(np.arange(t, t + self.action_horizon, dtype=np.int64), n_act - 1)

        imgs = [
            Image.fromarray(ep_data["head_rgb"][raw_t]),
            Image.fromarray(ep_data["left_rgb"][raw_t]),
            Image.fromarray(ep_data["right_rgb"][raw_t]),
        ]
        action_chunk = np.asarray(acts_all[raw_idxs], dtype=np.float32)

        elapsed_norm = float(
            min(meta["elapsed_steps"] / float(max(self.total_think_steps, 1)), 1.0)
        ) if meta["is_thinking"] > 0.5 else 0.0

        # Multi-variant `<think>` sampling: random in train (4x linguistic diversity), deterministic [0] in val
        think_inner = ""
        if meta["sample_type"] in ("think_trigger", "think_persist"):
            variants = self.ep_think_variants[meta["ep_idx"]]
            if not variants and not self.use_descriptive_think:
                raw_pt_vars = ep_data.get("think_variants")
                if isinstance(raw_pt_vars, list):
                    variants = [strip_think_tags(v) for v in raw_pt_vars if strip_think_tags(v)]
            if variants:
                if self.split == "val" or len(variants) == 1:
                    think_inner = variants[0]
                else:
                    v_idx = int(torch.randint(0, len(variants), (1,)).item())
                    think_inner = variants[v_idx]

        return {
            "images": imgs,
            "prompt": format_vla_prompt(ep_meta["instruction"], self.cot_prompt),
            "instruction": ep_meta["instruction"],
            "action": action_chunk,
            "sample_type": meta["sample_type"],
            "think_inner": think_inner,
            "is_thinking": float(meta["is_thinking"]),
            "elapsed_steps": float(meta["elapsed_steps"]),
            "elapsed_norm": elapsed_norm,
            "episode_id": ep_meta["episode_id"],
            "frame_idx": t,
        }


class CausalBatchCollator:
    """Builds right-padded multimodal batches with exact integer routing token IDs & weighted NTP labels.

    Sequence layout per sample:
      - `pure_distillation`: `[User prompt (with add_generation_prompt=True)]` (no assistant suffix)
      - `action`:            `[User prompt] + [<|action_start|>]` (1-token NTP supervision)
      - `think_trigger`:     `[User prompt] + [<think>, ...inner..., </think>, <|action_start|>]`
                             (full NTP supervision, first `<think>` token weighted by `think_trigger_weight`)
      - `think_persist`:     `[User prompt] + [<think>, ...inner..., </think>, <|action_start|>]`
                             (NTP labels all `-100` so mid-recovery frames NEVER pollute the trigger router!)
    """

    def __init__(
        self,
        processor: Any,
        mode: str = "persistent_think",
        think_trigger_weight: float = 2.5,
        action_start_weight: float = 1.0,
    ) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.mode = str(mode)
        self.think_trigger_weight = float(think_trigger_weight)
        self.action_start_weight = float(action_start_weight)
        self.pad_token_id = int(self.tokenizer.pad_token_id)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        input_id_seqs: List[torch.Tensor] = []
        label_seqs: List[torch.Tensor] = []
        weight_seqs: List[torch.Tensor] = []
        first_asst_positions: List[int] = []
        pixel_values_list: List[torch.Tensor] = []
        image_grid_list: List[torch.Tensor] = []

        for ex in batch:
            content = [{"type": "image", "image": im} for im in ex["images"]]
            content.append({"type": "text", "text": ex["prompt"]})
            msg = [{"role": "user", "content": content}]
            enc = self.processor.apply_chat_template(
                [msg],
                tokenize=True,
                padding=False,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            user_ids = enc["input_ids"][0]  # (S_user,)
            pixel_values_list.append(enc["pixel_values"])
            image_grid_list.append(enc["image_grid_thw"])

            user_len = int(user_ids.shape[0])
            first_asst_positions.append(user_len)
            s_type = ex["sample_type"]

            if self.mode == "pure_distillation":
                full_ids = user_ids
                labels = torch.full_like(full_ids, IGNORE_INDEX)
                weights = torch.zeros(full_ids.shape[0], dtype=torch.float32)
            elif s_type == "action":
                asst_ids = torch.tensor([ACTION_START_TOKEN_ID], dtype=torch.long)
                full_ids = torch.cat([user_ids, asst_ids], dim=0)
                labels = torch.cat(
                    [torch.full((user_len,), IGNORE_INDEX, dtype=torch.long), asst_ids], dim=0
                )
                weights = torch.cat(
                    [torch.zeros(user_len, dtype=torch.float32), torch.tensor([self.action_start_weight], dtype=torch.float32)],
                    dim=0,
                )
            else:
                inner_ids = self.tokenizer.encode(ex["think_inner"], add_special_tokens=False)
                asst_list = [THINK_START_TOKEN_ID] + list(inner_ids) + [THINK_END_TOKEN_ID, ACTION_START_TOKEN_ID]
                asst_ids = torch.tensor(asst_list, dtype=torch.long)
                full_ids = torch.cat([user_ids, asst_ids], dim=0)
                if s_type == "think_trigger":
                    labels = torch.cat(
                        [torch.full((user_len,), IGNORE_INDEX, dtype=torch.long), asst_ids], dim=0
                    )
                    w_asst = torch.ones(len(asst_list), dtype=torch.float32)
                    w_asst[0] = self.think_trigger_weight
                    weights = torch.cat([torch.zeros(user_len, dtype=torch.float32), w_asst], dim=0)
                else:  # think_persist: condition ONLY, mask NTP loss completely
                    labels = torch.full_like(full_ids, IGNORE_INDEX)
                    weights = torch.zeros(full_ids.shape[0], dtype=torch.float32)

            input_id_seqs.append(full_ids)
            label_seqs.append(labels)
            weight_seqs.append(weights)

        max_len = max(int(x.shape[0]) for x in input_id_seqs)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
        token_weights = torch.zeros((bsz, max_len), dtype=torch.float32)

        for i in range(bsz):
            seq_len = int(input_id_seqs[i].shape[0])
            input_ids[i, :seq_len] = input_id_seqs[i]
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = label_seqs[i]
            token_weights[i, :seq_len] = weight_seqs[i]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": torch.cat(pixel_values_list, dim=0),
            "image_grid_thw": torch.cat(image_grid_list, dim=0),
            "labels": labels,
            "token_weights": token_weights,
            "first_asst_pos": torch.tensor(first_asst_positions, dtype=torch.long),
            "actions": torch.as_tensor(np.stack([ex["action"] for ex in batch], axis=0), dtype=torch.float32),
            "is_thinking": torch.tensor([ex["is_thinking"] for ex in batch], dtype=torch.float32),
            "elapsed_steps": torch.tensor([ex["elapsed_steps"] for ex in batch], dtype=torch.float32),
            "elapsed_norm": torch.tensor([ex["elapsed_norm"] for ex in batch], dtype=torch.float32),
            "sample_types": [ex["sample_type"] for ex in batch],
        }


class LocalVQADataset(Dataset):
    """Dataset over locally distilled VQA JSONL + optional counterfactual `<think>` examples for Stage 3.1/3.2."""

    def __init__(
        self,
        vqa_jsonl: Path,
        think_manifest_path: Optional[Path] = None,
        think_repeat: int = 12,
        cot_prompt: str = DEFAULT_COT_PROMPT,
        cache_size: int = 256,
        preload: bool = False,
        shared_cache: Optional[_LRUEpisodeCache] = None,
    ) -> None:
        super().__init__()
        self._cache = shared_cache if shared_cache is not None else _LRUEpisodeCache(max_items=cache_size)
        self.samples: List[Dict[str, Any]] = []

        with open(Path(vqa_jsonl).resolve(), "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self.samples.append(
                        {
                            "kind": "vqa",
                            "episode_pt": rec["episode_pt"],
                            "frame_idx": int(rec["frame_idx"]),
                            "prompt": str(rec["question"]),
                            "answer": str(rec["answer"]),
                        }
                    )

        # Mix in rescue `<think>` trigger frames during Stage 3.1 warmup so lm_head also learns routing syntax early
        if think_manifest_path is not None and Path(think_manifest_path).is_file():
            manifest = json.loads(Path(think_manifest_path).read_text(encoding="utf-8"))
            for ep in manifest.get("episodes", []):
                if ep.get("split") == "val" or not ep.get("is_rescue"):
                    continue
                raw_vars = ep.get("think_variants")
                variants = [strip_think_tags(v) for v in raw_vars if strip_think_tags(v)] if isinstance(raw_vars, list) else []
                if not variants and ep.get("think_sentence"):
                    inner0 = strip_think_tags(ep["think_sentence"])
                    if inner0:
                        variants = [inner0]
                if not variants:
                    continue
                prompt = format_vla_prompt(ep["instruction"], cot_prompt)
                n_frames = int(ep["num_frames"])
                for r in range(max(1, int(think_repeat))):
                    fi = min(r, max(0, min(15, n_frames - 1)))
                    self.samples.append(
                        {
                            "kind": "think_warmup",
                            "episode_pt": ep["episode_pt"],
                            "frame_idx": fi,
                            "prompt": prompt,
                            "answer": variants[r % len(variants)],
                        }
                    )

        if preload and self.samples:
            uniq_pts = list(dict.fromkeys(s["episode_pt"] for s in self.samples))
            if len(uniq_pts) <= int(cache_size):
                self._cache.preload(uniq_pts)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sp = self.samples[idx]
        ep = self._cache.get(sp["episode_pt"])
        fi = min(max(0, int(sp["frame_idx"])), int(ep["head_rgb"].shape[0]) - 1)
        imgs = [
            Image.fromarray(ep["head_rgb"][fi]),
            Image.fromarray(ep["left_rgb"][fi]),
            Image.fromarray(ep["right_rgb"][fi]),
        ]
        return {
            "kind": sp["kind"],
            "images": imgs,
            "prompt": sp["prompt"],
            "answer": sp["answer"],
        }


class VQABatchCollator:
    """Right-padded standard SFT collator for Stage 3.1 warmup & Stage 3.2 VQA co-training."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.pad_token_id = int(self.tokenizer.pad_token_id)
        self.eos_token_id = int(self.tokenizer.eos_token_id)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        input_id_seqs: List[torch.Tensor] = []
        label_seqs: List[torch.Tensor] = []
        pixel_values_list: List[torch.Tensor] = []
        image_grid_list: List[torch.Tensor] = []

        for ex in batch:
            content = [{"type": "image", "image": im} for im in ex["images"]]
            content.append({"type": "text", "text": ex["prompt"]})
            msg = [{"role": "user", "content": content}]
            enc = self.processor.apply_chat_template(
                [msg],
                tokenize=True,
                padding=False,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            user_ids = enc["input_ids"][0]
            pixel_values_list.append(enc["pixel_values"])
            image_grid_list.append(enc["image_grid_thw"])

            ans_ids = self.tokenizer.encode(ex["answer"], add_special_tokens=False)
            if ex["kind"] == "think_warmup":
                asst_list = [THINK_START_TOKEN_ID] + list(ans_ids) + [THINK_END_TOKEN_ID, ACTION_START_TOKEN_ID]
            else:
                asst_list = list(ans_ids) + [self.eos_token_id]
            asst_ids = torch.tensor(asst_list, dtype=torch.long)

            full_ids = torch.cat([user_ids, asst_ids], dim=0)
            labels = torch.cat(
                [torch.full((int(user_ids.shape[0]),), IGNORE_INDEX, dtype=torch.long), asst_ids], dim=0
            )
            input_id_seqs.append(full_ids)
            label_seqs.append(labels)

        max_len = max(int(x.shape[0]) for x in input_id_seqs)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
        for i in range(bsz):
            seq_len = int(input_id_seqs[i].shape[0])
            input_ids[i, :seq_len] = input_id_seqs[i]
            attention_mask[i, :seq_len] = 1
            labels[i, :seq_len] = label_seqs[i]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": torch.cat(pixel_values_list, dim=0),
            "image_grid_thw": torch.cat(image_grid_list, dim=0),
            "labels": labels,
        }
