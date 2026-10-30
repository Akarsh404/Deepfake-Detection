"""
Video preprocessing for the deepfake detection pipeline.

Handles:
    - Video validation (codec, duration)
    - Audio extraction via ffmpeg
    - Frame sampling at configurable FPS
    - Temporal windowing (aligned with AVFF paper defaults)
"""

import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import (
    TEMP_DIR,
    VIDEO_FPS,
    VIDEO_FRAMES_PER_WINDOW,
    VIDEO_MAX_DURATION,
    VIDEO_MIN_DURATION,
    VIDEO_WINDOW_SECONDS,
)

logger = logging.getLogger(__name__)


def get_video_info(video_path: str) -> Dict:
    """
    Get video metadata using ffprobe.

    Returns dict with: duration, width, height, fps, codec, has_audio.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        video_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {result.stderr[:300]}")

        import json
        data = json.loads(result.stdout)

        # Extract info
        duration = float(data.get("format", {}).get("duration", 0))
        video_stream = None
        has_audio = False

        for stream in data.get("streams", []):
            if stream["codec_type"] == "video" and video_stream is None:
                video_stream = stream
            elif stream["codec_type"] == "audio":
                has_audio = True

        info = {
            "duration": duration,
            "has_audio": has_audio,
        }

        if video_stream:
            info["width"] = int(video_stream.get("width", 0))
            info["height"] = int(video_stream.get("height", 0))
            info["codec"] = video_stream.get("codec_name", "unknown")

            # Parse FPS
            fps_str = video_stream.get("r_frame_rate", "30/1")
            if "/" in fps_str:
                num, den = fps_str.split("/")
                info["fps"] = float(num) / float(den) if float(den) > 0 else 30.0
            else:
                info["fps"] = float(fps_str)

        return info

    except FileNotFoundError:
        raise RuntimeError(
            "ffprobe not found. Please install ffmpeg: "
            "brew install ffmpeg (macOS) or apt install ffmpeg (Linux)"
        )


def validate_video(video_path: str) -> Dict:
    """
    Validate video meets requirements.

    Returns video info dict. Raises ValueError if invalid.
    """
    info = get_video_info(video_path)

    if info["duration"] < VIDEO_MIN_DURATION:
        raise ValueError(
            f"Video too short ({info['duration']:.1f}s). "
            f"Minimum duration is {VIDEO_MIN_DURATION}s."
        )

    if info["duration"] > VIDEO_MAX_DURATION:
        raise ValueError(
            f"Video too long ({info['duration']:.1f}s). "
            f"Maximum duration is {VIDEO_MAX_DURATION}s."
        )

    return info


def extract_audio(
    video_path: str,
    output_path: Optional[str] = None,
    sample_rate: int = 16000,
) -> str:
    """
    Extract audio track from video using ffmpeg.

    Returns path to extracted WAV file.
    """
    if output_path is None:
        output_path = str(
            TEMP_DIR / f"audio_{Path(video_path).stem}.wav"
        )

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn",  # No video
        "-ar", str(sample_rate),
        "-ac", "1",  # Mono
        "-f", "wav",
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {result.stderr[:300]}")

    return output_path


def extract_frames(
    video_path: str,
    fps: int = VIDEO_FPS,
    max_frames: Optional[int] = None,
) -> List[Tuple[np.ndarray, float]]:
    """
    Extract frames from video at specified FPS.

    Args:
        video_path: Path to video file.
        fps: Frames per second to extract.
        max_frames: Maximum number of frames to extract.

    Returns:
        List of (frame_bgr, timestamp_seconds) tuples.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30.0

    frame_interval = max(1, int(video_fps / fps))
    frames = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / video_fps
            frames.append((frame, timestamp))

            if max_frames and len(frames) >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return frames


def create_temporal_windows(
    frames: List[Tuple[np.ndarray, float]],
    window_seconds: float = VIDEO_WINDOW_SECONDS,
    frames_per_window: int = VIDEO_FRAMES_PER_WINDOW,
) -> List[Dict]:
    """
    Divide frames into temporal windows.

    Returns list of dicts with:
        - frames: list of frame arrays
        - timestamps: list of timestamps
        - start_time: window start
        - end_time: window end
    """
    if not frames:
        return []

    windows = []
    total_duration = frames[-1][1] if frames else 0

    # Slide by half-window
    step_seconds = window_seconds / 2
    start_time = 0.0

    while start_time < total_duration:
        end_time = start_time + window_seconds

        # Get frames within window
        window_frames = [
            (f, t) for f, t in frames
            if start_time <= t < end_time
        ]

        if len(window_frames) < 2:
            start_time += step_seconds
            continue

        # Sample frames_per_window from window
        if len(window_frames) > frames_per_window:
            indices = np.linspace(0, len(window_frames) - 1, frames_per_window, dtype=int)
            window_frames = [window_frames[i] for i in indices]

        windows.append({
            "frames": [f for f, _ in window_frames],
            "timestamps": [t for _, t in window_frames],
            "start_time": round(start_time, 2),
            "end_time": round(min(end_time, total_duration), 2),
        })

        start_time += step_seconds

    return windows
