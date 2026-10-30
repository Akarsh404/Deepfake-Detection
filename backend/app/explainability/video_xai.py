"""
Video Explainability (XAI) — Frame-level Grad-CAM, temporal analysis, and cross-modal evidence.

Generates:
    A. Frame-level visual explanation (Grad-CAM on suspicious frames)
    B. Temporal probability graph
    C. Audio evidence (delegates to audio_xai)
    D. Cross-modal summary
"""

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from app.config import STATIC_DIR, TEMP_DIR

logger = logging.getLogger(__name__)

XAI_VIDEO_DIR = STATIC_DIR / "xai" / "video"
XAI_VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def generate_suspicious_frame_explanations(
    video_path: str,
    suspicious_frames: List[Dict],
    image_detector,
    device: torch.device,
    max_frames: int = 5,
) -> List[Dict[str, Any]]:
    """
    Generate Grad-CAM explanations for the most suspicious frames.

    Returns list of frame explanation dicts with paths to original/overlay images.
    """
    if image_detector is None or not suspicious_frames:
        return []

    from app.preprocessing.video import extract_frames
    from app.preprocessing.face import crop_face, detect_faces
    from app.explainability.image_xai import generate_gradcam

    result_id = str(uuid.uuid4())[:8]
    frames_with_ts = extract_frames(video_path)

    explanations = []

    for i, sf in enumerate(suspicious_frames[:max_frames]):
        target_ts = sf["timestamp"]

        # Find closest frame
        closest = min(frames_with_ts, key=lambda ft: abs(ft[1] - target_ts))
        frame, ts = closest

        # Detect and crop face
        faces = detect_faces(frame)
        if not faces:
            continue

        face_crop = crop_face(frame, bbox=faces[0])
        if face_crop is None:
            continue

        # Save temp for Grad-CAM
        temp_path = str(TEMP_DIR / f"suspicious_{result_id}_{i}.jpg")
        cv2.imwrite(temp_path, face_crop)

        try:
            gradcam_result = generate_gradcam(
                model=image_detector._model,
                image_path=temp_path,
                target_class=1,  # Explain "fake" prediction
                device=device,
            )

            # Also save the full frame (not just face crop) for context
            full_frame_filename = f"frame_{result_id}_{i}.jpg"
            full_frame_path = XAI_VIDEO_DIR / full_frame_filename

            # Draw face bbox on full frame
            frame_annotated = frame.copy()
            x, y, w, h = faces[0]
            cv2.rectangle(frame_annotated, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.imwrite(str(full_frame_path), frame_annotated)

            explanations.append({
                "timestamp": round(ts, 2),
                "fake_probability": sf["fake_probability"],
                "original_path": gradcam_result["original_path"],
                "overlay_path": gradcam_result["overlay_path"],
                "heatmap_path": gradcam_result["heatmap_path"],
                "full_frame_path": f"/static/xai/video/{full_frame_filename}",
            })
        except Exception as e:
            logger.warning(f"Grad-CAM failed for frame at {ts:.2f}s: {e}")
        finally:
            Path(temp_path).unlink(missing_ok=True)

    return explanations


def generate_temporal_graph(
    window_scores: List[Dict],
    video_duration: float,
    overall_label: str,
    overall_probability: Optional[float],
) -> str:
    """
    Generate temporal probability graph (time → deepfake probability).

    Returns path to saved graph image (relative URL).
    """
    result_id = str(uuid.uuid4())[:8]

    fig, ax = plt.subplots(1, 1, figsize=(12, 4))

    if window_scores:
        timestamps = [ws.get("timestamp", 0) for ws in window_scores]
        probs = [ws.get("fake_probability", 0) for ws in window_scores]

        # Plot probability curve
        ax.plot(timestamps, probs, "o-", color="#e74c3c", linewidth=2,
                markersize=5, label="Fake probability")
        ax.fill_between(timestamps, probs, alpha=0.15, color="#e74c3c")

        # Threshold line
        ax.axhline(y=0.5, color="#f39c12", linestyle="--", linewidth=1.5,
                   label="Detection threshold (0.5)")

        # Highlight suspicious regions
        for ws in window_scores:
            if ws.get("fake_probability", 0) > 0.5:
                ts = ws.get("timestamp", 0)
                ax.axvspan(ts - 0.3, ts + 0.3, alpha=0.15, color="red")

    ax.set_xlabel("Time (seconds)", fontsize=11)
    ax.set_ylabel("Fake Probability", fontsize=11)
    ax.set_title(
        f"Temporal Deepfake Analysis — Verdict: {overall_label.upper()}",
        fontsize=13, fontweight="bold"
    )
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, max(video_duration, 1))
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    filename = f"temporal_{result_id}.png"
    save_path = XAI_VIDEO_DIR / filename
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return f"/static/xai/video/{filename}"


def generate_video_explanation(
    video_path: str,
    prediction: Dict[str, Any],
    image_detector=None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    Generate complete video explanation package.

    Returns dict with frame explanations, temporal graph, audio evidence,
    and cross-modal summary.
    """
    result = {}

    # A. Frame-level visual explanation
    suspicious = prediction.get("suspicious_frames", [])
    frame_explanations = generate_suspicious_frame_explanations(
        video_path, suspicious, image_detector, device,
    )
    result["frame_explanations"] = frame_explanations

    # B. Temporal graph
    window_scores = prediction.get("window_scores", [])
    video_duration = prediction.get("video_duration", 0)
    temporal_graph_path = generate_temporal_graph(
        window_scores, video_duration,
        prediction.get("label", "unknown"),
        prediction.get("probability"),
    )
    result["temporal_graph_path"] = temporal_graph_path

    # C. Audio evidence
    audio_score = prediction.get("audio_score")
    if audio_score is not None:
        try:
            from app.explainability.audio_xai import generate_audio_explanation
            from app.preprocessing.video import extract_audio

            audio_path = extract_audio(video_path)

            # Get audio window scores from prediction if available
            audio_explanation = generate_audio_explanation(
                audio_path=audio_path,
                window_scores=prediction.get("audio_window_scores", []),
                overall_probability=audio_score,
                overall_label="fake" if audio_score > 0.5 else "real",
            )
            result["audio_explanation"] = audio_explanation
        except Exception as e:
            logger.warning(f"Audio explanation generation failed: {e}")
            result["audio_explanation"] = {"available": False, "reason": str(e)}
    else:
        result["audio_explanation"] = {"available": False, "reason": "Audio analysis not available"}

    # D. Cross-modal summary
    visual_score = prediction.get("visual_score")
    modalities = prediction.get("modalities_available", {})

    summary_parts = []
    if modalities.get("visual") and visual_score is not None:
        visual_label = "suspicious" if visual_score > 0.5 else "consistent with authentic"
        summary_parts.append(
            f"Visual analysis: {visual_label} "
            f"(anomaly score: {visual_score:.2f})"
        )
    if modalities.get("audio") and audio_score is not None:
        audio_label = "suspicious" if audio_score > 0.5 else "consistent with authentic"
        summary_parts.append(
            f"Audio analysis: {audio_label} "
            f"(anomaly score: {audio_score:.2f})"
        )

    if summary_parts:
        description = (
            "Cross-modal analysis summary:\n"
            + "\n".join(f"  • {part}" for part in summary_parts)
            + "\n\nNote: These are model-generated anomaly assessments, "
            "not definitive proof of manipulation. The model highlights "
            "regions and patterns of interest for further investigation."
        )
    else:
        description = (
            "Insufficient modality data for cross-modal analysis. "
            "Please ensure the video contains both visual and audio content."
        )

    result["description"] = description
    result["analysis_type"] = prediction.get("analysis_type", "unknown")

    return result
