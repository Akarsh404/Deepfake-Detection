"""
Audio preprocessing for the deepfake detection pipeline.

Handles:
    - Format conversion (MP3/M4A/OGG → WAV) via ffmpeg
    - Resampling to 16 kHz mono
    - Windowing with configurable duration and overlap
    - Normalization
"""

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchaudio

from app.config import (
    AUDIO_MAX_DURATION,
    AUDIO_OVERLAP_SECONDS,
    AUDIO_SAMPLE_RATE,
    AUDIO_WINDOW_SECONDS,
    TEMP_DIR,
)

logger = logging.getLogger(__name__)


def convert_to_wav(input_path: str, output_path: Optional[str] = None) -> str:
    """
    Convert audio to WAV format using ffmpeg.

    Args:
        input_path: Path to input audio file.
        output_path: Optional output path. If None, creates temp file.

    Returns:
        Path to the WAV file.
    """
    if output_path is None:
        output_path = str(
            TEMP_DIR / f"converted_{Path(input_path).stem}.wav"
        )

    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ar", str(AUDIO_SAMPLE_RATE),
        "-ac", "1",  # mono
        "-f", "wav",
        output_path,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg conversion failed: {result.stderr[:500]}"
            )
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg not found. Please install ffmpeg: "
            "brew install ffmpeg (macOS) or apt install ffmpeg (Linux)"
        )

    return output_path


def load_audio(
    audio_path: str,
    target_sr: int = AUDIO_SAMPLE_RATE,
) -> Tuple[torch.Tensor, int]:
    """
    Load audio file and resample to target sample rate.

    Automatically converts non-WAV formats via ffmpeg.

    Args:
        audio_path: Path to audio file.
        target_sr: Target sample rate.

    Returns:
        Tuple of (waveform tensor [1, num_samples], sample_rate).
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Convert if not WAV
    if path.suffix.lower() not in {".wav"}:
        logger.info(f"Converting {path.suffix} to WAV...")
        audio_path = convert_to_wav(audio_path)

    # Try loading with available backends (avoid torchcodec dependency)
    try:
        waveform, sr = torchaudio.load(audio_path, backend="soundfile")
    except (RuntimeError, TypeError):
        try:
            waveform, sr = torchaudio.load(audio_path, backend="ffmpeg")
        except (RuntimeError, TypeError):
            # Oldest torchaudio versions don't have backend param
            waveform, sr = torchaudio.load(audio_path)

    # Convert to mono if stereo
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=target_sr
        )
        waveform = resampler(waveform)
        sr = target_sr

    return waveform, sr


def get_audio_duration(waveform: torch.Tensor, sample_rate: int) -> float:
    """Get audio duration in seconds."""
    return waveform.shape[-1] / sample_rate


def window_audio(
    waveform: torch.Tensor,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    window_seconds: float = AUDIO_WINDOW_SECONDS,
    overlap_seconds: float = AUDIO_OVERLAP_SECONDS,
) -> List[Tuple[torch.Tensor, float, float]]:
    """
    Divide audio into overlapping windows.

    Args:
        waveform: Audio tensor [1, num_samples].
        sample_rate: Sample rate.
        window_seconds: Window duration in seconds.
        overlap_seconds: Overlap duration in seconds.

    Returns:
        List of (window_tensor, start_time, end_time) tuples.
    """
    total_samples = waveform.shape[-1]
    window_samples = int(window_seconds * sample_rate)
    step_samples = int((window_seconds - overlap_seconds) * sample_rate)

    if step_samples <= 0:
        step_samples = window_samples // 2

    windows = []
    start = 0

    while start < total_samples:
        end = min(start + window_samples, total_samples)
        window = waveform[:, start:end]

        # Pad if window is too short (less than half the expected size)
        if window.shape[-1] < window_samples // 2:
            break
        elif window.shape[-1] < window_samples:
            padding = torch.zeros(1, window_samples - window.shape[-1])
            window = torch.cat([window, padding], dim=-1)

        start_time = start / sample_rate
        end_time = end / sample_rate

        windows.append((window, start_time, end_time))
        start += step_samples

    # If no windows created (very short audio), use entire waveform
    if not windows:
        if total_samples < window_samples:
            padding = torch.zeros(1, window_samples - total_samples)
            padded = torch.cat([waveform, padding], dim=-1)
        else:
            padded = waveform[:, :window_samples]
        windows.append((padded, 0.0, total_samples / sample_rate))

    return windows


def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Normalize waveform to [-1, 1] range."""
    max_val = waveform.abs().max()
    if max_val > 0:
        waveform = waveform / max_val
    return waveform
