"""Render tool observations from the simulator's actual camera calibration and motion."""

from __future__ import annotations

import base64
import io
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np
import transforms3d as t3d
from PIL import Image, ImageDraw

from etude.sim.robotwin_env import capture_head_rgb


def _encode(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _grid(panels: Sequence[Image.Image], columns: int = 3) -> Image.Image:
    width, height = panels[0].size
    columns = min(len(panels), columns)
    canvas = Image.new("RGB", (width * columns, height * math.ceil(len(panels) / columns)), "#17202b")
    for i, panel in enumerate(panels):
        canvas.paste(panel, ((i % columns) * width, (i // columns) * height))
    return canvas


def _label(image: Image.Image, title: str) -> None:
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 18), fill="#17202b")
    draw.text((6, 3), title, fill="white")


def grasp_candidate_image(
    task_env: Any, center_xyz: Sequence[float], points: Sequence[dict[str, Any]], *, obb: bool
) -> str | None:
    """One panel per candidate so coincident grasp points remain distinguishable."""
    head = Image.fromarray(capture_head_rgb(task_env))
    config = task_env.cameras.get_config().get("head_camera")
    if not config or not points:
        return None
    intrinsic = np.asarray(config["intrinsic_cv"], dtype=float)
    extrinsic = np.asarray(config["extrinsic_cv"], dtype=float)

    def project(xyz: Sequence[float]) -> np.ndarray | None:
        camera_xyz = extrinsic[:3, :3] @ np.asarray(xyz) + extrinsic[:3, 3]
        if not np.isfinite(camera_xyz).all() or camera_xyz[2] <= 0:
            return None
        pixel = intrinsic @ camera_xyz
        return pixel[:2] / pixel[2]

    center = project(center_xyz)
    crop_width, crop_height = max(1, head.width // 2), max(1, head.height // 2)
    x0 = int(np.clip(center[0] - crop_width / 2, 0, head.width - crop_width)) if center is not None else 0
    y0 = int(np.clip(center[1] - crop_height / 2, 0, head.height - crop_height)) if center is not None else 0
    crop = head.crop((x0, y0, x0 + crop_width, y0 + crop_height))
    scale = np.array([224 / crop_width, 168 / crop_height])
    crop = crop.resize((224, 168), Image.Resampling.BILINEAR)
    panels = []
    for point in points:
        panel = crop.copy()
        if obb:
            site = np.asarray(point["tcp_xyz"])
            frame = t3d.quaternions.quat2mat(point["grasp_pose_xyz_wxyz"][3:])
            forward, jaw = frame[:, 0], frame[:, 1]
            arm = point.get("arm", "")
            title = f"#{point['grasp_candidate_id']} {arm} {point['grasp_type']}"
            if point.get("failed_pickup_here"):
                title = f"#{point['grasp_candidate_id']}  pickup failed here"
        else:
            pose = point["pose_xyz_wxyz"]
            site = np.asarray(pose[:3])
            frame = t3d.quaternions.quat2mat(pose[3:])
            # RoboTwin's contact-to-gripper frame takes gripper x and y from -contact y and z.
            forward, jaw = -frame[:, 1], -frame[:, 2]
            title = f"Contact point {point['id']}"
        draw = ImageDraw.Draw(panel)
        pair = point.get("gripper_contact_pair_xyz") if obb else None
        jaw_start, jaw_end = pair or (site - 0.022 * jaw, site + 0.022 * jaw)
        for start, end, color in (
            (site - 0.045 * forward, site, "#00e9ff"),
            (jaw_start, jaw_end, "#ff5cd3"),
        ):
            a, b = project(start), project(end)
            if a is not None and b is not None:
                a, b = (a - (x0, y0)) * scale, (b - (x0, y0)) * scale
                draw.line([tuple(a), tuple(b)], fill=color, width=3)
        pixel = project(site)
        if pixel is not None:
            x, y = (pixel - (x0, y0)) * scale
            if 0 <= x < panel.width and 0 <= y < panel.height:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ffe552", outline="#17202b", width=1)
            else:
                title += " (off image)"
        _label(panel, title)
        panels.append(panel)
    return _encode(_grid(panels))


class MotionObservation:
    """Keep sampled motion for review and render native action boundaries for the VLM."""

    def __init__(self, task_env: Any, arm: str):
        self.env = task_env
        self.arm = arm
        self.frames: list[Image.Image] = []
        self.panels: list[Image.Image] = []
        self.last_marked_frame = 0

    def sample(self) -> None:
        frame = Image.fromarray(capture_head_rgb(self.env))
        frame.thumbnail((320, 240), Image.Resampling.BILINEAR)
        self.frames.append(frame)

    def mark(self, label: str, *, sample: bool = False) -> None:
        if sample or not self.frames:
            self.sample()
        head = self.frames[-1].resize((224, 168), Image.Resampling.BILINEAR)
        panel = Image.new("RGB", (224, 262), "#17202b")
        panel.paste(head, (0, 19))
        current_frame = len(self.frames) - 1
        if current_frame - self.last_marked_frame > 1:
            mid = self.frames[(self.last_marked_frame + current_frame) // 2].copy()
            mid.thumbnail((112, 74), Image.Resampling.BILINEAR)
            panel.paste(mid, (0, 187))
        self.last_marked_frame = current_frame
        if getattr(self.env.cameras, "collect_wrist_camera", False):
            wrist = getattr(self.env.cameras, f"{self.arm}_camera", None)
            if wrist is not None:
                wrist.take_picture()
                rgba = wrist.get_picture("Color")
                image = Image.fromarray((rgba[:, :, :3] * 255).clip(0, 255).astype(np.uint8))
                image.thumbnail((112, 74), Image.Resampling.BILINEAR)
                panel.paste(image, (112 + (112 - image.width) // 2, 187))
        _label(panel, label)
        self.panels.append(panel)

    def payload(self, *, video: bool = False, archive_clip: bool = True) -> dict[str, Any]:
        if not self.panels:
            return {}
        payload = {"visual_feedback_b64": _encode(_grid(self.panels))}
        if len(self.frames) > 1 and video:
            from imageio_ffmpeg import get_ffmpeg_exe

            # Keep both ends of the motion when reducing a long tool observation.
            indices = np.linspace(0, len(self.frames) - 1, min(len(self.frames), 32), dtype=int)
            width, height = self.frames[0].size
            raw = b"".join(self.frames[index].tobytes() for index in indices)
            try:
                with TemporaryDirectory(prefix="etude-motion-") as directory:
                    video_path = Path(directory) / "motion.mp4"
                    subprocess.run([
                        get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-filter_threads", "1",
                        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                        "-framerate", "8", "-i", "pipe:0", "-pix_fmt", "yuv420p",
                        "-threads", "1", "-movflags", "+faststart", str(video_path),
                    ], input=raw, capture_output=True, check=True, timeout=10)
                    payload["motion_video_b64"] = base64.b64encode(video_path.read_bytes()).decode("ascii")
            except (OSError, subprocess.SubprocessError):
                payload["video_feedback_error"] = "Motion clip encoding failed. The storyboard is available."
        elif len(self.frames) > 1 and archive_clip:
            buffer = io.BytesIO()
            self.frames[0].save(
                buffer, format="WEBP", save_all=True, append_images=self.frames[1:],
                duration=105, loop=0, quality=72,
            )
            payload["motion_clip_b64"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        return payload
