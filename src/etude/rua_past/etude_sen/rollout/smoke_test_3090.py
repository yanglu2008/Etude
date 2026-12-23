"""Step 1 3090 smoke tests: (1) RoboTwin hanging_mug RGB-D, (2) VLAct + ProgressHead, (3) Online VLM API, (4) SAM2/GDINO."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch
import yaml
from PIL import Image

ETUDE_ROOT = Path(__file__).resolve().parents[3]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))


def test_robotwin_rgbd(root: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    from etude.sim import RoboTwinContext, build_task_args, capture_head_rgb, create_task_env

    t0 = time.perf_counter()
    sim_root = root / "simulators" / "RoboTwin" / "simulator"
    task_args = build_task_args(sim_root, "hanging_mug", "demo_clean", enable_depth=True)
    env = create_task_env(sim_root, "hanging_mug")
    with RoboTwinContext(sim_root):
        env.setup_demo(now_ep_num=0, seed=100000, is_test=True, **task_args)
        obs = env.get_obs()
        head_rgb = obs["observation"]["head_camera"]["rgb"].copy()
        left_rgb = obs["observation"]["left_camera"]["rgb"].copy()
        right_rgb = obs["observation"]["right_camera"]["rgb"].copy()
        head_depth = np.asarray(obs["observation"]["head_camera"]["depth"], dtype=np.float32)

        # Benchmark 10 fast head captures
        t_cap0 = time.perf_counter()
        for _ in range(10):
            _ = capture_head_rgb(env)
        ms_per_head_cap = (time.perf_counter() - t_cap0) * 100.0
        env.close_env(clear_cache=True)

    finite = np.isfinite(head_depth) & (head_depth > 0)
    res = {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "head_rgb_shape": list(head_rgb.shape),
        "head_depth_shape": list(head_depth.shape),
        "head_depth_finite_ratio": round(float(finite.mean()), 4),
        "head_depth_range": [round(float(head_depth[finite].min()), 3), round(float(head_depth[finite].max()), 3)],
        "ms_per_head_rgb_capture": round(ms_per_head_cap, 2),
    }
    return res, head_rgb, left_rgb, right_rgb


def test_vlact_and_progress(root: Path, device_str: str, head_rgb, left_rgb, right_rgb) -> dict:
    from etude.progress import ProgressHead
    from etude.vla import VLActQwenPIPolicy

    device = torch.device(device_str)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    policy = VLActQwenPIPolicy(
        ckpt_dir=root / "checkpoints/vla/starvla/VLAct_Qwen3PI_Robotwin_Finetune",
        base_vlm_dir=root / "checkpoints/vlm/Qwen3-VL-4B-Instruct",
        expert_config_json=root / "configs/qwen3_0.6b_config.json",
        vlact_root=root / "third_party/VLAct",
        device=device_str,
    )
    t_load = time.perf_counter() - t0

    prog_ckpt = torch.load(
        root / "checkpoints/progress_head/robotwin_clean10/progress_head_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    head = ProgressHead(int(prog_ckpt["input_dim"]), int(prog_ckpt["hidden_dim"]), dropout=0.0).to(device)
    head.load_state_dict(prog_ckpt["state_dict"])
    head.eval()

    t_inf0 = time.perf_counter()
    actions, pooled = policy.predict_chunk_and_feature(
        images_rgb=[head_rgb, left_rgb, right_rgb],
        instruction="Hang the mug on the mug rack.",
        seed=42,
    )
    with torch.no_grad():
        p_out = head(pooled.to(device), h_prev=pooled.to(device))
        p_val = float(p_out["progress"][0].item())
        dp_val = float(p_out["delta_progress"][0].item())
    t_inf = time.perf_counter() - t_inf0

    alloc_gb = torch.cuda.memory_allocated(device) / 2**30
    peak_gb = torch.cuda.max_memory_allocated(device) / 2**30
    del policy, head
    torch.cuda.empty_cache()

    return {
        "status": "PASS",
        "load_sec": round(t_load, 2),
        "infer_sec": round(t_inf, 3),
        "actions_shape": list(actions.shape),
        "actions_min_max": [round(float(actions.min()), 3), round(float(actions.max()), 3)],
        "pooled_emb_shape": list(pooled.shape),
        "progress_p": round(p_val, 4),
        "delta_p_self": round(dp_val, 4),
        "vram_alloc_gb": round(alloc_gb, 2),
        "vram_peak_gb": round(peak_gb, 2),
    }


def test_vlm_api(root: Path, head_rgb: np.ndarray) -> dict:
    api_cfg_path = root / "configs" / "api.yaml"
    with open(api_cfg_path, "r", encoding="utf-8") as f:
        api_cfg = yaml.safe_load(f)

    # Support providers[default_provider] and flat api.yaml schemas cleanly without printing secrets
    if "providers" in api_cfg:
        prov_name = api_cfg.get("default_provider") or next(iter(api_cfg["providers"].keys()))
        prov = api_cfg["providers"][prov_name]
    else:
        prov = api_cfg.get("vlm") or api_cfg.get("openai") or api_cfg

    base_url = prov.get("base_url") or prov.get("api_base")
    api_key = prov.get("api_key")
    model_name = prov.get("model") or prov.get("vlm_model")

    buf = io.BytesIO()
    Image.fromarray(head_rgb).save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": "Briefly describe the objects on the table in one sentence."},
                ],
            }
        ],
        "max_tokens": 80,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    resp = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=45,
    )
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    reply = data["choices"][0]["message"]["content"]
    return {
        "status": "PASS",
        "model": model_name,
        "http_status": resp.status_code,
        "latency_sec": round(elapsed, 2),
        "reply": reply,
    }


def test_grounded_sam2(root: Path, device_str: str, head_rgb: np.ndarray) -> dict:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

    device = torch.device(device_str)
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    pil_img = Image.fromarray(head_rgb)

    gdino_dir = str(root / "checkpoints/perception/grounding-dino-base")
    gd_proc = AutoProcessor.from_pretrained(gdino_dir)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_dir).to(device).eval()

    inputs = gd_proc(images=pil_img, text="mug. wooden rack.", return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = gd_model(**inputs)
    det = gd_proc.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.25,
        text_threshold=0.25,
        target_sizes=[pil_img.size[::-1]],
    )[0]
    boxes = det["boxes"].detach().cpu().numpy()
    labels = det.get("text_labels", det.get("labels", []))
    scores = det["scores"].detach().cpu().numpy()

    sam2_dir = str(root / "checkpoints/perception/sam2.1-hiera-large")
    sam_proc = Sam2Processor.from_pretrained(sam2_dir)
    sam_model = Sam2Model.from_pretrained(sam2_dir).to(device).eval()

    mask_pixels = 0
    if len(boxes) > 0:
        box = [boxes[0].tolist()]
        sam_in = sam_proc(images=pil_img, input_boxes=[box], return_tensors="pt").to(device)
        with torch.inference_mode():
            sam_out = sam_model(**sam_in, multimask_output=False)
        masks = sam_proc.post_process_masks(
            sam_out.pred_masks.cpu(),
            sam_in["original_sizes"],
        )[0]
        mask_pixels = int((masks[0, 0] > 0).sum().item())

    peak_gb = torch.cuda.max_memory_allocated(device) / 2**30
    del gd_model, sam_model
    torch.cuda.empty_cache()

    return {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "num_detections": int(len(boxes)),
        "top_labels": [str(x) for x in list(labels)[:4]],
        "top_scores": [round(float(x), 3) for x in scores[:4]],
        "top_mask_pixels": mask_pixels,
        "vram_peak_gb": round(peak_gb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    root = Path(args.etude_root).resolve()
    results = {"device": args.device, "gpu_name": torch.cuda.get_device_name(args.device)}

    print("[Smoke 1/4] RoboTwin hanging_mug RGB-D...", flush=True)
    rt_res, head_rgb, left_rgb, right_rgb = test_robotwin_rgbd(root)
    results["robotwin_rgbd"] = rt_res
    print("  ->", rt_res, flush=True)

    print("[Smoke 2/4] VLAct_Qwen3PI_Robotwin_Finetune + ProgressHead...", flush=True)
    vla_res = test_vlact_and_progress(root, args.device, head_rgb, left_rgb, right_rgb)
    results["vlact_progress"] = vla_res
    print("  ->", vla_res, flush=True)

    print("[Smoke 3/4] Online VLM API connectivity...", flush=True)
    try:
        api_res = test_vlm_api(root, head_rgb)
    except Exception as exc:
        api_res = {"status": "FAIL", "error": repr(exc)}
    results["vlm_api"] = api_res
    print("  ->", api_res, flush=True)

    print("[Smoke 4/4] GroundingDINO + SAM2.1-Hiera-Large...", flush=True)
    try:
        perc_res = test_grounded_sam2(root, args.device, head_rgb)
    except Exception as exc:
        perc_res = {"status": "FAIL", "error": repr(exc)}
    results["grounded_sam2"] = perc_res
    print("  ->", perc_res, flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[Smoke] Saved to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
