"""Clean standalone wrapper around VLAct QwenPI_v4 (VLAct_Qwen3PI_Robotwin_Finetune)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoConfig, AutoModelForCausalLM

from etude.vla_train.just_causal.common.tokens import (
    format_instruction_with_frequency,
    resolve_vlact_checkpoint_profile,
)

# RoboTwin/LeRobot order: [L_arm(0..5), L_grip(6), R_arm(7..12), R_grip(13)]
# VLAct Agilex order:     [L_arm(0..5), R_arm(6..11), L_grip(12), R_grip(13)]
VLACT_TO_LEROBOT = [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]
LEROBOT_TO_VLACT = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]


def _ensure_vlact_importable(vlact_root: Path) -> None:
    vlact_str = str(Path(vlact_root).resolve())
    if vlact_str not in sys.path:
        sys.path.insert(0, vlact_str)
    from starVLA.training.trainer_utils.overwatch import PureOverwatch

    if not hasattr(PureOverwatch, "log"):
        PureOverwatch.log = lambda self, msg, *args, **kwargs: self.warning(msg, *args, **kwargs)


class VLActQwenPIPolicy:
    """Single-pass Base VLA inference returning both 32-step RoboTwin actions and pooled VLM feature (2560-D)."""

    def __init__(
        self,
        ckpt_dir: Path,
        base_vlm_dir: Path,
        expert_config_json: Path,
        vlact_root: Path,
        device: str = "cuda:0",
        attn_implementation: Optional[str] = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir).resolve()
        self.base_vlm_dir = Path(base_vlm_dir).resolve()
        self.expert_config_json = Path(expert_config_json).resolve()
        self.device = torch.device(device)

        _ensure_vlact_importable(vlact_root)
        import starVLA.model.framework.QwenPI_v4 as qpi_mod
        import starVLA.model.modules.vlm.QWen3 as qwen3_mod
        from starVLA.model.framework.QwenPI_v4 import Qwen_PI_v4

        cfg = OmegaConf.load(self.ckpt_dir / "config.yaml")
        cfg.framework.qwenvl.base_vlm = str(self.base_vlm_dir)
        cfg.framework.action_model.expert_model_path = str(self.expert_config_json)
        cfg.trainer.enable_gradient_checkpointing = False
        self.cfg = cfg

        # Load dataset statistics
        with open(self.ckpt_dir / "dataset_statistics.json", "r", encoding="utf-8") as f:
            stats_all = json.load(f)
        unnorm_key = next(iter(stats_all.keys()))
        self.action_stats = stats_all[unnorm_key]["action"]

        # Determine wrap vs min_max action normalization and unified_norm frequency from config
        self.profile = resolve_vlact_checkpoint_profile(self.ckpt_dir)
        data_mix = str(cfg.datasets.vla_data.get("data_mix", "")).lower()
        self.joint_unnorm_mode = "wrap" if "wrap" in data_mix else "stats"
        self.control_frequency = self.profile.control_frequency

        buckets = cfg.datasets.vla_data.get("image_size_buckets", None)
        self.image_size_buckets: List[Tuple[int, int]] = (
            [(int(b[0]), int(b[1])) for b in buckets] if buckets else []
        )
        img_sz = cfg.datasets.vla_data.get("image_size", [224, 224])
        self.image_size: Tuple[int, int] = (int(img_sz[0]), int(img_sz[1]))

        if attn_implementation is None:
            try:
                import flash_attn  # noqa: F401
                attn_impl = "flash_attention_2"
            except Exception:
                attn_impl = "sdpa"
        else:
            attn_impl = attn_implementation
        self.attn_implementation = attn_impl

        # Build QwenPI_v4 skeleton cleanly from local JSON config + local Qwen3-VL-4B
        orig_expert_load = qpi_mod.AutoModelForCausalLM.from_pretrained
        orig_vlm_load = qwen3_mod.Qwen3VLForConditionalGeneration.from_pretrained

        def _load_expert(path, *args, **kwargs):
            if str(path).endswith(".json"):
                c = AutoConfig.from_pretrained(path)
                return AutoModelForCausalLM.from_config(c, dtype=kwargs.get("dtype", torch.bfloat16))
            return orig_expert_load(path, *args, **kwargs)

        def _load_vlm(path, *args, **kwargs):
            kwargs["attn_implementation"] = attn_impl
            return orig_vlm_load(path, *args, **kwargs)

        qpi_mod.AutoModelForCausalLM.from_pretrained = _load_expert
        qwen3_mod.Qwen3VLForConditionalGeneration.from_pretrained = _load_vlm
        try:
            self.model = Qwen_PI_v4(cfg)
        finally:
            qpi_mod.AutoModelForCausalLM.from_pretrained = orig_expert_load
            qwen3_mod.Qwen3VLForConditionalGeneration.from_pretrained = orig_vlm_load

        ckpt_files = sorted((self.ckpt_dir / "checkpoints").glob("*.pt"))
        if not ckpt_files:
            raise FileNotFoundError(f"No .pt checkpoint found under {self.ckpt_dir / 'checkpoints'}")
        ckpt_path = ckpt_files[-1]
        self.ckpt_path = ckpt_path

        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_vocab = int(sd["qwen_vl_interface.model.lm_head.weight"].shape[0])
        curr_vocab = int(self.model.qwen_vl_interface.model.lm_head.weight.shape[0])
        if ckpt_vocab != curr_vocab:
            self.model.qwen_vl_interface.model.resize_token_embeddings(ckpt_vocab, mean_resizing=False)

        self.model.load_state_dict(sd, strict=True)
        del sd
        self.model = self.model.to(device=self.device, dtype=torch.bfloat16).eval()

    def _resize_to_pil(self, img_rgb: np.ndarray) -> Image.Image:
        arr = np.asarray(img_rgb, dtype=np.uint8)
        h, w = arr.shape[:2]
        if self.image_size_buckets:
            ar = w / float(h)
            tw, th = min(self.image_size_buckets, key=lambda sz: abs((sz[0] / float(sz[1])) - ar))
        else:
            tw, th = self.image_size
        resized = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
        return Image.fromarray(resized)

    def _unnormalize_to_robotwin(self, raw_actions_vlact: np.ndarray) -> np.ndarray:
        """Convert raw model output (T, 14) in VLAct order to physical RoboTwin qpos order (T, 14)."""
        mask = np.asarray(self.action_stats.get("mask", [True] * 12 + [False, False]), dtype=bool)
        raw = np.asarray(raw_actions_vlact, dtype=np.float32)
        out = np.empty_like(raw)

        if self.joint_unnorm_mode == "wrap":
            # Wrap-mode: 12 arm joints are directly predicted in wrapped radians [-pi, pi]
            out[..., mask] = (raw[..., mask] + np.pi) % (2.0 * np.pi) - np.pi
            # Grippers (~mask) are trained binary [0, 1]
            out[..., ~mask] = np.clip(raw[..., ~mask], 0.0, 1.0)
        else:
            clipped = np.clip(raw, -1.0, 1.0)
            hi = np.asarray(self.action_stats["max"], dtype=np.float32)
            lo = np.asarray(self.action_stats["min"], dtype=np.float32)
            out[..., mask] = 0.5 * (clipped[..., mask] + 1.0) * (hi[mask] - lo[mask]) + lo[mask]
            out[..., ~mask] = np.clip(raw[..., ~mask], 0.0, 1.0)

        return out[..., VLACT_TO_LEROBOT].astype(np.float32)

    @torch.inference_mode()
    def predict_chunk_and_feature(
        self,
        images_rgb: Sequence[np.ndarray],
        instruction: str,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """Run one VLM forward pass + 4-step Euler flow matching.

        Args:
            images_rgb: 3 RGB uint8 arrays `[head_rgb, left_wrist_rgb, right_wrist_rgb]`.
            instruction: Natural language task instruction (CoT_prompt applied automatically).
            seed: Optional deterministic noise seed for flow matching.

        Returns:
            actions_robotwin: `(32, 14)` float32 physical RoboTwin qpos targets.
            pooled_emb: `(1, 2560)` float32 masked mean-pooled VLM last hidden state (for ProgressHead).
        """
        pil_imgs = [self._resize_to_pil(im) for im in images_rgb]
        eff_instruction = format_instruction_with_frequency(str(instruction), control_frequency=self.control_frequency)
        last_hidden, prefix_hidden, qwen_inputs = self.model._encode_qwen_hidden(
            batch_images=[pil_imgs],
            instructions=[eff_instruction],
        )

        # Masked mean-pool over valid non-padding tokens -> (1, 2560) float32
        attn_mask = qwen_inputs.get("attention_mask", None)
        if attn_mask is not None:
            m = attn_mask.unsqueeze(-1).to(dtype=torch.float32, device=last_hidden.device)
            pooled = (last_hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        else:
            pooled = last_hidden.float().mean(dim=1)

        # Euler flow-matching integration through Qwen3-0.6B expert
        with torch.autocast("cuda", dtype=torch.float32):
            bsz = prefix_hidden.shape[0]
            dtype = prefix_hidden.dtype
            gen = None
            if seed is not None:
                gen = torch.Generator(device=self.device).manual_seed(int(seed))
            x_t = torch.randn(
                bsz,
                self.model.action_horizon,
                self.model.action_dim,
                device=self.device,
                dtype=dtype,
                generator=gen,
            )
            n_steps = int(self.model.num_inference_timesteps)
            dt = 1.0 / float(n_steps)
            for step_i in range(n_steps):
                t_val = step_i / float(n_steps)
                t = torch.full((bsz,), t_val, device=self.device, dtype=dtype)
                time_cond = self.model._embed_timestep(t)
                v_pred = self.model._expert_forward(x_t, prefix_hidden, time_cond)
                x_t = x_t + dt * v_pred

        raw_vlact = x_t[0].detach().float().cpu().numpy()
        actions_rt = self._unnormalize_to_robotwin(raw_vlact)
        return actions_rt, pooled.detach().float()
