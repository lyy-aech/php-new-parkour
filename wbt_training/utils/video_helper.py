"""Shared headless IsaacSim video recording helpers for PHP evaluation scripts.

Uses Holosoma's native ``IsaacSimVideoRecorder`` without modifying
``thirdparty/holosoma``, then moves/transcodes the best captured clip to the
requested output ``.mp4`` path.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from pathlib import Path
from typing import Any

from holosoma.config_types.logger import DisabledLoggerConfig
from holosoma.config_types.video import CartesianCameraConfig, VideoConfig
from loguru import logger


def make_headless_video_logger(
    save_dir: str | Path,
    *,
    width: int = 960,
    height: int = 540,
    interval: int = 1,
    camera_offset: tuple[float, float, float] = (2.2, 2.2, 1.1),
) -> DisabledLoggerConfig:
    """Build a ``DisabledLoggerConfig`` enabling headless IsaacSim MP4 capture.

    Uses raw ``mp4`` inside Holosoma's writer to avoid its 300 kbps maxrate cap
    on higher resolutions; :func:`finalize_recorded_video` transcodes to crisp
    H.264 (``yuv420p``) via ``ffmpeg`` when available.
    """
    return DisabledLoggerConfig(
        headless_recording=True,
        video=VideoConfig(
            enabled=True,
            interval=interval,
            width=width,
            height=height,
            playback_rate=1.0,
            output_format="mp4",
            save_dir=str(save_dir),
            upload_to_wandb=False,
            show_command_overlay=False,
            record_env_id=0,
            camera=CartesianCameraConfig(
                offset=list(camera_offset),
                target_offset=[0.0, 0.0, 0.3],
                smoothing=0.92,
                tracking_body_name="auto",
            ),
            use_recording_thread=False,
            vertical_fov=45.0,
        ),
    )


def ensure_recording_started(env: Any, *, restart: bool = False) -> None:
    """Ensure ``env.simulator.video_recorder`` is actively capturing frames."""
    vr = getattr(getattr(env, "simulator", None), "video_recorder", None)
    if vr is None or not vr.enabled:
        return
    if restart and vr.is_recording:
        # Discard any pre-reposition frames before restarting clean capture.
        vr._clear_frame_buffer()
        vr._is_recording = False
    if not vr.is_recording:
        vr.start_recording(episode_id=0)


def finalize_recorded_video(
    env: Any,
    scratch_dir: str | Path,
    out_mp4: str | Path,
) -> Path | None:
    """Stop active recording and export the longest captured clip to ``out_mp4``."""
    vr = getattr(getattr(env, "simulator", None), "video_recorder", None)
    if vr is not None and vr.is_recording:
        vr.stop_recording()

    scratch = Path(scratch_dir)
    mp4s = sorted(scratch.glob("*.mp4"), key=lambda p: p.stat().st_size, reverse=True)
    if not mp4s:
        logger.warning(f"[Video] No .mp4 produced in {scratch}")
        return None

    best = mp4s[0]
    dst = Path(out_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(best),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(dst),
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as exc:
            logger.warning(f"[Video] ffmpeg H.264 transcode failed ({exc}); copying raw mp4")
            shutil.copy2(best, dst)
    else:
        shutil.copy2(best, dst)

    logger.info(f"[Video] Saved {dst} ({dst.stat().st_size / 1024:.1f} KB)")
    return dst


def with_headless_video(
    cfg: Any,
    scratch_dir: str | Path,
    *,
    width: int = 960,
    height: int = 540,
) -> Any:
    """Return a copy of ``ExperimentConfig`` configured for headless video capture."""
    return dataclasses.replace(
        cfg,
        logger=make_headless_video_logger(scratch_dir, width=width, height=height),
    )
