"""Lightweight resident Flask HTTP server for VLAct_Qwen3PI_Robotwin_Finetune + ProgressHead.

Intended to run on 3090 (`amax`) with `CUDA_VISIBLE_DEVICES=1`, bound to `127.0.0.1:18101`.
Provides:
  - GET  /health  -> model status, device, VRAM usage, uptime, request count
  - POST /predict -> 3 lossless PNG RGB images + instruction -> actions (32,14) + progress p_t / delta_p / pooled_emb
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image

ETUDE_ROOT = Path(__file__).resolve().parents[3]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))

from etude.progress import ProgressHead
from etude.vla import VLActQwenPIPolicy


def _decode_rgb_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _decode_f32_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    return np.frombuffer(raw, dtype=np.float32).copy()


def _encode_f32_b64(arr: np.ndarray) -> str:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return base64.b64encode(arr_f32.tobytes()).decode("ascii")


def create_app(
    etude_root: Path,
    device_str: str = "cuda:0",
    progress_ckpt_rel: str = "checkpoints/progress_head/robotwin_clean10/progress_head_best.pt",
) -> Flask:
    root = Path(etude_root).resolve()
    device = torch.device(device_str)
    t_start = time.perf_counter()

    print(f"[VLAServer] Loading VLAct_Qwen3PI_Robotwin_Finetune + ProgressHead on {device}...", flush=True)
    policy = VLActQwenPIPolicy(
        ckpt_dir=root / "checkpoints/vla/starvla/VLAct_Qwen3PI_Robotwin_Finetune",
        base_vlm_dir=root / "checkpoints/vlm/Qwen3-VL-4B-Instruct",
        expert_config_json=root / "configs/qwen3_0.6b_config.json",
        vlact_root=root / "third_party/VLAct",
        device=device_str,
    )
    prog_ckpt_path = root / progress_ckpt_rel
    prog_ckpt = torch.load(prog_ckpt_path, map_location="cpu", weights_only=False)
    head = ProgressHead(
        input_dim=int(prog_ckpt["input_dim"]),
        hidden_dim=int(prog_ckpt["hidden_dim"]),
        dropout=0.0,
    ).to(device)
    head.load_state_dict(prog_ckpt["state_dict"])
    head.eval()

    load_sec = time.perf_counter() - t_start
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(
        f"[VLAServer] Ready in {load_sec:.1f}s | gpu={gpu_name} | "
        f"vram_alloc={torch.cuda.memory_allocated(device)/2**30:.2f}GB | "
        f"vram_reserved={torch.cuda.memory_reserved(device)/2**30:.2f}GB",
        flush=True,
    )

    app = Flask(__name__)
    # Quiet Werkzeug per-request spam
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    lock = threading.Lock()
    state: Dict[str, Any] = {
        "started_at": time.time(),
        "load_sec": round(load_sec, 2),
        "num_requests": 0,
    }

    @app.route("/health", methods=["GET"])
    def health():
        vram_alloc = torch.cuda.memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        vram_res = torch.cuda.memory_reserved(device) / 2**30 if device.type == "cuda" else 0.0
        vram_peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        return jsonify(
            {
                "status": "ok",
                "ready": True,
                "model_name": "VLAct_Qwen3PI_Robotwin_Finetune",
                "ckpt_path": str(policy.ckpt_path),
                "progress_ckpt": str(prog_ckpt_path),
                "attn_implementation": policy.attn_implementation,
                "joint_unnorm_mode": policy.joint_unnorm_mode,
                "device": str(device),
                "gpu_name": gpu_name,
                "vram_alloc_gb": round(vram_alloc, 3),
                "vram_reserved_gb": round(vram_res, 3),
                "vram_peak_gb": round(vram_peak, 3),
                "load_sec": state["load_sec"],
                "uptime_sec": round(time.time() - state["started_at"], 1),
                "num_requests": state["num_requests"],
            }
        )

    @app.route("/predict", methods=["POST"])
    def predict():
        payload = request.get_json(force=True)
        images_b64 = payload.get("images_b64")
        instruction = payload.get("instruction")
        if not images_b64 or len(images_b64) != 3 or not instruction:
            return jsonify({"error": "Required: images_b64 (list of 3) and instruction (str)"}), 400

        seed = payload.get("seed", None)
        return_emb = bool(payload.get("return_emb", False))
        h_prev_b64: Optional[str] = payload.get("h_prev_b64_f32", None)

        imgs_rgb = [_decode_rgb_b64(b) for b in images_b64]
        h_prev_tensor = None
        if h_prev_b64 is not None:
            h_prev_np = _decode_f32_b64(h_prev_b64).reshape(1, -1)
            h_prev_tensor = torch.from_numpy(h_prev_np).to(device)

        t0 = time.perf_counter()
        with lock:
            actions, pooled = policy.predict_chunk_and_feature(
                images_rgb=imgs_rgb,
                instruction=str(instruction),
                seed=None if seed is None else int(seed),
            )
            with torch.inference_mode():
                p_out = head(pooled.to(device), h_prev=h_prev_tensor)
                p_val = float(p_out["progress"][0].item())
                dp_val = float(p_out["delta_progress"][0].item()) if "delta_progress" in p_out else None
            state["num_requests"] += 1
        infer_ms = (time.perf_counter() - t0) * 1000.0

        resp: Dict[str, Any] = {
            "actions": actions.tolist(),
            "actions_shape": list(actions.shape),
            "progress": p_val,
            "delta_progress": dp_val,
            "infer_ms": round(infer_ms, 2),
        }
        if return_emb:
            emb_np = pooled[0].detach().float().cpu().numpy()
            resp["pooled_emb_shape"] = list(emb_np.shape)
            resp["pooled_emb_b64_f32"] = _encode_f32_b64(emb_np)
        return jsonify(resp)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Resident VLAct + ProgressHead HTTP server")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18101)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    app = create_app(etude_root=Path(args.etude_root), device_str=args.device)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
