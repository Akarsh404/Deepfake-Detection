"""
Audio Explainability (XAI) — Spectrogram visualization and temporal attribution.

Generates:
    - Log-mel spectrogram of the audio
    - Window-level attribution overlay
    - Suspicious interval identification
"""

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torchaudio

from app.config import AUDIO_SAMPLE_RATE, STATIC_DIR
from app.preprocessing.audio import load_audio, get_audio_duration

logger = logging.getLogger(__name__)

XAI_AUDIO_DIR = STATIC_DIR / "xai" / "audio"
XAI_AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def generate_spectrogram(
    audio_path: str,
    output_path: Optional[str] = None,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> str:
    """
    Generate and save a log-mel spectrogram visualization.

    Returns:
        Path to the saved spectrogram image (relative URL).
    """
    result_id = str(uuid.uuid4())[:8]

    waveform, sr = load_audio(audio_path, target_sr=sample_rate)

    # Generate mel spectrogram
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    mel_spec = mel_transform(waveform)
    log_mel_spec = torch.log(mel_spec + 1e-9)

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 4))
    spec_data = log_mel_spec.squeeze().numpy()
    duration = get_audio_duration(waveform, sr)
    extent = [0, duration, 0, sr / 2 / 1000]  # time in seconds, freq in kHz

    im = ax.imshow(
        spec_data,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="magma",
    )
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_ylabel("Frequency (kHz)", fontsize=10)
    ax.set_title("Log-Mel Spectrogram", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Log Magnitude")
    plt.tight_layout()

    filename = f"spectrogram_{result_id}.png"
    save_path = XAI_AUDIO_DIR / filename
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return f"/static/xai/audio/{filename}"


def generate_attribution_overlay(
    audio_path: str,
    window_scores: List[Dict[str, Any]],
    overall_label: str,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> str:
    """
    Generate spectrogram with window-level attribution overlay.
    Highlights suspicious temporal regions based on per-window fake probability.

    Returns:
        Path to the saved attribution image (relative URL).
    """
    result_id = str(uuid.uuid4())[:8]

    waveform, sr = load_audio(audio_path, target_sr=sample_rate)
    duration = get_audio_duration(waveform, sr)

    # Generate spectrogram
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_mels=128, n_fft=1024, hop_length=512,
    )
    mel_spec = mel_transform(waveform)
    log_mel_spec = torch.log(mel_spec + 1e-9).squeeze().numpy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), height_ratios=[3, 1])

    # Top: spectrogram with overlays
    ax_spec = axes[0]
    extent = [0, duration, 0, sr / 2 / 1000]
    ax_spec.imshow(
        log_mel_spec, aspect="auto", origin="lower",
        extent=extent, cmap="magma",
    )

    # Overlay suspicious regions
    for ws in window_scores:
        if ws["fake_probability"] > 0.5:
            alpha = min(ws["fake_probability"] * 0.6, 0.5)
            ax_spec.axvspan(
                ws["start_time"], ws["end_time"],
                alpha=alpha, color="red", zorder=2,
            )

    ax_spec.set_ylabel("Frequency (kHz)", fontsize=10)
    ax_spec.set_title(
        f"Audio Analysis — Verdict: {overall_label.upper()}",
        fontsize=12, fontweight="bold",
    )

    # Legend
    real_patch = mpatches.Patch(color="green", alpha=0.3, label="Model: likely real")
    fake_patch = mpatches.Patch(color="red", alpha=0.3, label="Model: suspicious region")
    ax_spec.legend(handles=[real_patch, fake_patch], loc="upper right", fontsize=8)

    # Bottom: window score timeline
    ax_timeline = axes[1]
    for ws in window_scores:
        mid = (ws["start_time"] + ws["end_time"]) / 2
        width = ws["end_time"] - ws["start_time"]
        color = "red" if ws["fake_probability"] > 0.5 else "green"
        alpha = 0.4 + 0.4 * ws["fake_probability"]
        ax_timeline.bar(mid, ws["fake_probability"], width=width * 0.9,
                       color=color, alpha=alpha, edgecolor="gray", linewidth=0.5)

    ax_timeline.axhline(y=0.5, color="orange", linestyle="--", linewidth=1, label="Threshold")
    ax_timeline.set_xlabel("Time (s)", fontsize=10)
    ax_timeline.set_ylabel("Fake Prob.", fontsize=10)
    ax_timeline.set_ylim(0, 1)
    ax_timeline.set_xlim(0, duration)
    ax_timeline.legend(fontsize=8)

    plt.tight_layout()

    filename = f"attribution_{result_id}.png"
    save_path = XAI_AUDIO_DIR / filename
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return f"/static/xai/audio/{filename}"


def identify_suspicious_intervals(
    window_scores: List[Dict[str, Any]],
    threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """
    Identify contiguous suspicious intervals from window scores.

    Returns:
        List of dicts with start_time, end_time, avg_probability.
    """
    suspicious = []
    current_interval = None

    for ws in window_scores:
        if ws["fake_probability"] > threshold:
            if current_interval is None:
                current_interval = {
                    "start_time": ws["start_time"],
                    "end_time": ws["end_time"],
                    "scores": [ws["fake_probability"]],
                }
            else:
                current_interval["end_time"] = ws["end_time"]
                current_interval["scores"].append(ws["fake_probability"])
        else:
            if current_interval is not None:
                suspicious.append({
                    "start_time": round(current_interval["start_time"], 2),
                    "end_time": round(current_interval["end_time"], 2),
                    "avg_probability": round(
                        float(np.mean(current_interval["scores"])), 4
                    ),
                })
                current_interval = None

    # Close final interval
    if current_interval is not None:
        suspicious.append({
            "start_time": round(current_interval["start_time"], 2),
            "end_time": round(current_interval["end_time"], 2),
            "avg_probability": round(
                float(np.mean(current_interval["scores"])), 4
            ),
        })

    return suspicious


def generate_audio_explanation(
    audio_path: str,
    window_scores: List[Dict[str, Any]],
    overall_probability: float,
    overall_label: str,
) -> Dict[str, Any]:
    """
    Generate complete audio explanation package.

    Returns:
        Dict with spectrogram_path, attribution_path, window_scores,
        suspicious_intervals, description.
    """
    spectrogram_path = generate_spectrogram(audio_path)

    attribution_path = generate_attribution_overlay(
        audio_path, window_scores, overall_label,
    )

    suspicious_intervals = identify_suspicious_intervals(window_scores)

    # Descriptive text
    if suspicious_intervals:
        interval_desc = ", ".join(
            f"{si['start_time']:.1f}s–{si['end_time']:.1f}s"
            for si in suspicious_intervals[:5]
        )
        description = (
            f"The model identified {len(suspicious_intervals)} suspicious "
            f"temporal interval(s): {interval_desc}. "
            f"Red-highlighted regions on the spectrogram indicate areas where "
            f"the model's anomaly score exceeds the detection threshold. "
            f"These are model-highlighted regions of interest, not definitive "
            f"proof of audio manipulation."
        )
    else:
        description = (
            "The model did not identify significant anomalous regions in this "
            "audio sample. All temporal windows scored below the detection threshold. "
            "This represents the model's assessment and does not guarantee authenticity."
        )

    return {
        "spectrogram_path": spectrogram_path,
        "attribution_path": attribution_path,
        "window_scores": window_scores,
        "suspicious_intervals": suspicious_intervals,
        "description": description,
    }
