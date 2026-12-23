#!/usr/bin/env python3
"""Verify the configured RUA gateway with a synthetic image and ordered video."""

import argparse
import base64
import io
import json
import os
import re
import secrets
import subprocess
import time
from pathlib import Path

import requests
import yaml
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image


MODELS = ("deepseek-flash", "glm-5.3-flash")
COLORS = ("red", "green", "blue", "yellow", "cyan", "magenta")
REPORT_TOOL = {
    "type": "function",
    "function": {
        "name": "report_colors",
        "description": "Report colors in visual order.",
        "parameters": {
            "type": "object",
            "properties": {"colors": {"type": "array", "items": {"type": "string", "enum": list(COLORS)}}},
            "required": ["colors"],
        },
    },
}


class QuotaStop(Exception):
    pass


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def data_url(kind, payload):
    return f"data:{kind};base64," + base64.b64encode(payload).decode("ascii")


def probe(provider, model, block, expected, role="user"):
    model_key = provider["api_key"]
    direct_mode = model == "deepseek-flash"
    instructions = (
        "Call report_colors once with all the full-screen colors you actually see, in chronological order. "
        "For a still image report its one color. Use color names from the tool schema."
    )
    tools = [REPORT_TOOL]
    messages = [{"role": "system", "content": instructions}]
    if role == "tool":
        tools.append({
            "type": "function", "function": {
                "name": "inspect_motion", "description": "Return a motion clip.",
                "parameters": {"type": "object", "properties": {}},
            },
        })
        messages.extend([
            {"role": "user", "content": "Inspect the motion clip and report the observed colors."},
            {"role": "assistant", "content": None, "reasoning_content": "Inspect the clip before reporting.", "tool_calls": [{
                "id": "motion", "type": "function", "function": {"name": "inspect_motion", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "motion", "content": [block]},
        ])
    else:
        messages.append({"role": "user", "content": [{"type": "text", "text": instructions}, block]})

    def check_error(status, message):
        message = message.replace(model_key, "[REDACTED]")
        if status in (402, 429) or re.search(
            r"quota_exceeded|insufficient_quota|insufficient.balance|credit.balance|"
            r"rate_limit_exceeded|余额不足|额度耗尽|配额不足",
            message, flags=re.IGNORECASE,
        ):
            raise QuotaStop({"code": "GATEWAY_LIMIT", "http_status": status, "model": model, "input": block["type"]})
        message = re.sub(r"(?i)\b(?:sk-|bearer\s+)[a-z0-9._-]+", "[REDACTED]", message)
        return message[:380]

    started = time.monotonic()
    names = {}
    arguments = {}
    returned = None
    finish = None
    usage = None
    payload = {
        "model": model, "messages": messages, "tools": tools,
        "tool_choice": "required" if direct_mode else "auto",
        "temperature": 0, "max_tokens": 4096,
        "stream": True, "stream_options": {"include_usage": True},
    }
    if direct_mode:
        payload["thinking"] = {"type": "disabled"}
    with requests.post(
        provider["base_url"].rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {model_key}"},
        json=payload,
        stream=True, timeout=(10, 60),
    ) as response:
        if not response.ok:
            return {"accepted": False, "http_status": response.status_code, "error": check_error(response.status_code, response.text)}
        response.encoding = "utf-8"
        for line in response.iter_lines(decode_unicode=True):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                return {"accepted": False, "http_status": 200, "error": check_error(200, json.dumps(event["error"], ensure_ascii=False))}
            returned = event.get("model") or returned
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                for tool in (choice.get("delta") or {}).get("tool_calls", []):
                    index = tool.get("index", 0)
                    function = tool.get("function") or {}
                    names[index] = names.get(index, "") + function.get("name", "")
                    arguments[index] = arguments.get(index, "") + function.get("arguments", "")
    recognized = None
    for index, name in names.items():
        if name == "report_colors":
            try:
                recognized = json.loads(arguments.get(index, "")).get("colors")
            except (ValueError, AttributeError):
                pass
            break
    return {
        "accepted": True, "http_status": 200, "model_returned": returned,
        "correct_order": recognized == expected, "observed": recognized, "expected": expected,
        "tool_names": list(names.values()), "finish_reason": finish, "usage": usage,
        "wall_sec": round(time.monotonic() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    models = parser.parse_args().model or MODELS
    job = Path(os.environ["ETUDE_JOB_DIR"])
    progress = Path(os.environ["ETUDE_JOB_PROGRESS"])
    output = job / "model_capabilities.json"
    config = yaml.safe_load(Path("configs/api.yaml").read_text())
    provider = config["providers"][config.get("default_provider") or next(iter(config["providers"]))]

    result = {}
    image = io.BytesIO()
    Image.new("RGB", (192, 128), "cyan").save(image, format="PNG")
    image_block = {"type": "image_url", "image_url": {"url": data_url("image/png", image.getvalue())}}
    clip = job / "ordered_colors.mp4"
    sequence = secrets.SystemRandom().sample(COLORS, 4)
    frames = b"".join(Image.new("RGB", (192, 128), color).tobytes() for color in sequence)
    subprocess.run([
        get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", "192x128", "-framerate", "1", "-i", "pipe:0", "-vf", "fps=8",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip),
    ], input=frames, check=True)
    video_block = {"type": "video_url", "video_url": {"url": data_url("video/mp4", clip.read_bytes())}}

    step = None
    try:
        for model in models:
            result[model] = {}
            for step, block, expected, role in (
                ("image_tool", image_block, ["cyan"], "user"),
                ("video_user", video_block, sequence, "user"),
                ("video_tool", video_block, sequence, "tool"),
            ):
                if role == "tool" and not result[model]["video_user"].get("correct_order"):
                    continue
                try:
                    report = probe(provider, model, block, expected, role)
                except (requests.RequestException, ValueError) as error:
                    report = {"accepted": None, "inconclusive": type(error).__name__}
                result[model][step] = report
                write_json(output, result)
                write_json(progress, {"progress": {name: list(cases) for name, cases in result.items()}, "outputs": {"capabilities": str(output)}})
    except QuotaStop as error:
        write_json(output, result)
        write_json(progress, {
            "progress": {"completed": {name: list(cases) for name, cases in result.items()}, "stopped_at": step},
            "error": error.args[0], "outputs": {"capabilities": str(output)},
        })
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
