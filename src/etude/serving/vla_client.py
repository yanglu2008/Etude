"""Lightweight HTTP client and accuracy/latency verifier for the resident VLAct + ProgressHead server."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import requests
import torch
from PIL import Image

ETUDE_ROOT = Path(__file__).resolve().parents[3]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))


def _encode_png_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_f32_b64(arr: np.ndarray) -> str:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return base64.b64encode(arr_f32.tobytes()).decode("ascii")


def _decode_f32_b64(b64_str: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64_str), dtype=np.float32).copy()


class VLAServerClient:
    """HTTP client talking to `etude.serving.vla_server`."""

    def __init__(self, base_url: str = "http://127.0.0.1:18101", timeout_s: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.session = requests.Session()

    def health(self) -> Dict[str, Any]:
        resp = self.session.get(f"{self.base_url}/health", timeout=10.0)
        resp.raise_for_status()
        return resp.json()

    def predict(
        self,
        images_rgb: Sequence[np.ndarray],
        instruction: str,
        seed: Optional[int] = None,
        h_prev: Optional[np.ndarray] = None,
        return_emb: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "images_b64": [_encode_png_b64(im) for im in images_rgb],
            "instruction": str(instruction),
            "seed": seed,
            "return_emb": bool(return_emb),
        }
        if h_prev is not None:
            payload["h_prev_b64_f32"] = _encode_f32_b64(h_prev)

        t0 = time.perf_counter()
        resp = self.session.post(f"{self.base_url}/predict", json=payload, timeout=self.timeout_s)
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        data = resp.json()
        out: Dict[str, Any] = {
            "actions": np.asarray(data["actions"], dtype=np.float32),
            "progress": float(data["progress"]),
            "delta_progress": None if data.get("delta_progress") is None else float(data["delta_progress"]),
            "server_infer_ms": float(data["infer_ms"]),
            "client_rtt_ms": round(rtt_ms, 2),
        }
        if return_emb and "pooled_emb_b64_f32" in data:
            out["pooled_emb"] = _decode_f32_b64(data["pooled_emb_b64_f32"])
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify resident VLA Server health, latency, and numerical parity")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:18101")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument(
        "--episode-dir",
        type=str,
        default=str(ETUDE_ROOT / "outputs/step1_hanging_mug_10ep/hanging_mug_ep01_seed100001_FAIL"),
    )
    parser.add_argument("--num-bench", type=int, default=10)
    parser.add_argument("--check-direct-parity", action="store_true")
    parser.add_argument("--direct-device", type=str, default="cuda:0")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    client = VLAServerClient(args.url)
    health_before = client.health()
    print("[Client] /health:", json.dumps(health_before, indent=2), flush=True)

    # Grab real hanging_mug frames + instruction from Step 1 episode
    ep_dir = Path(args.episode_dir).resolve()
    trace = torch.load(ep_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
    instruction = str(trace["instruction"])
    # Use recorded chunk-0 head RGB (and replay_trace has chunk_snapshots; for 3-view parity test use head + rotated/same or real sim frame)
    head0 = np.asarray(trace["chunk_snapshots"][0]["head_rgb"], dtype=np.uint8)
    head_mid = np.asarray(trace["chunk_snapshots"][min(5, len(trace["chunk_snapshots"]) - 1)]["head_rgb"], dtype=np.uint8)
    images = [head0, head_mid, head0]

    # Warmup call + capture embedding
    warm = client.predict(images, instruction=instruction, seed=42, return_emb=True)
    emb0 = warm["pooled_emb"]
    print(
        f"[Client] Warmup: actions={warm['actions'].shape}, p={warm['progress']:.4f}, "
        f"emb={emb0.shape}, rtt={warm['client_rtt_ms']:.1f}ms (server={warm['server_infer_ms']:.1f}ms)",
        flush=True,
    )

    # Benchmark N warm calls (with h_prev to exercise delta_p path too)
    rtts = []
    srv_ms = []
    ref_out = None
    for i in range(args.num_bench):
        res = client.predict(images, instruction=instruction, seed=42, h_prev=emb0, return_emb=(i == 0))
        rtts.append(res["client_rtt_ms"])
        srv_ms.append(res["server_infer_ms"])
        if i == 0:
            ref_out = res

    health_after = client.health()
    report: Dict[str, Any] = {
        "server_url": args.url,
        "health_before": health_before,
        "health_after": health_after,
        "test_episode": ep_dir.name,
        "test_instruction": instruction,
        "bench_calls": args.num_bench,
        "client_rtt_ms": {
            "mean": round(float(np.mean(rtts)), 2),
            "median": round(float(np.median(rtts)), 2),
            "p95": round(float(np.percentile(rtts, 95)), 2),
            "min": round(float(np.min(rtts)), 2),
            "max": round(float(np.max(rtts)), 2),
        },
        "server_infer_ms": {
            "mean": round(float(np.mean(srv_ms)), 2),
            "median": round(float(np.median(srv_ms)), 2),
        },
        "sample_progress": round(float(ref_out["progress"]), 6),
        "sample_delta_progress": round(float(ref_out["delta_progress"]), 6),
    }

    if args.check_direct_parity:
        from etude.progress import ProgressHead
        from etude.vla import VLActQwenPIPolicy

        root = Path(args.etude_root).resolve()
        dev = torch.device(args.direct_device)
        print(f"[Client] Loading direct VLActQwenPIPolicy on {dev} for bit/numerical parity check...", flush=True)
        policy = VLActQwenPIPolicy(
            ckpt_dir=root / "checkpoints/vla/starvla/VLAct_Qwen3PI_Robotwin_Finetune",
            base_vlm_dir=root / "checkpoints/vlm/Qwen3-VL-4B-Instruct",
            expert_config_json=root / "configs/qwen3_0.6b_config.json",
            vlact_root=root / "third_party/VLAct",
            device=args.direct_device,
        )
        prog_ckpt = torch.load(
            root / "checkpoints/progress_head/robotwin_clean10/progress_head_best.pt",
            map_location="cpu",
            weights_only=False,
        )
        head = ProgressHead(int(prog_ckpt["input_dim"]), int(prog_ckpt["hidden_dim"]), dropout=0.0).to(dev)
        head.load_state_dict(prog_ckpt["state_dict"])
        head.eval()

        direct_actions, direct_pooled = policy.predict_chunk_and_feature(images, instruction=instruction, seed=42)
        with torch.inference_mode():
            p_out = head(direct_pooled.to(dev), h_prev=torch.from_numpy(emb0.reshape(1, -1)).to(dev))
            direct_p = float(p_out["progress"][0].item())
            direct_dp = float(p_out["delta_progress"][0].item())

        act_diff = np.abs(ref_out["actions"] - direct_actions)
        emb_diff = np.abs(ref_out["pooled_emb"] - direct_pooled[0].cpu().numpy())
        report["direct_parity"] = {
            "max_action_abs_diff": float(act_diff.max()),
            "mean_action_abs_diff": float(act_diff.mean()),
            "max_emb_abs_diff": float(emb_diff.max()),
            "progress_abs_diff": abs(float(ref_out["progress"]) - direct_p),
            "delta_progress_abs_diff": abs(float(ref_out["delta_progress"]) - direct_dp),
        }
        print("[Client] Direct parity:", json.dumps(report["direct_parity"], indent=2), flush=True)

    print("\n[Client] Final Verification Report:\n" + json.dumps(report, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
