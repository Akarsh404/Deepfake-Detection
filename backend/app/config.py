"""
Centralized configuration for the Deepfake Detection System.
All settings are configurable via environment variables with sensible defaults.
No hardcoded absolute paths.
"""

import os
import torch
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent  # backend/
CHECKPOINTS_DIR = Path(os.environ.get(
    "CHECKPOINTS_DIR", str(BASE_DIR / "checkpoints")
))
TEMP_DIR = Path(os.environ.get(
    "TEMP_DIR", str(BASE_DIR / "temp")
))
STATIC_DIR = Path(os.environ.get(
    "STATIC_DIR", str(BASE_DIR / "static")
))

# Ensure directories exist
TEMP_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE_NAME = os.environ.get("DEVICE", "auto")

if DEVICE_NAME == "auto":
    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")
else:
    DEVICE = torch.device(DEVICE_NAME)

# ── Model Checkpoints ───────────────────────────────────────────────────────
IMAGE_MODEL_CHECKPOINT = os.environ.get(
    "IMAGE_MODEL_CHECKPOINT",
    str(CHECKPOINTS_DIR / "efficientnet_deepfake.pth")
)

# Wav2Vec2 audio deepfake model directory (HuggingFace format)
AUDIO_MODEL_DIR = os.environ.get(
    "AUDIO_MODEL_DIR",
    str(CHECKPOINTS_DIR / "audio_deepfake_model")
)

# Legacy AASIST checkpoint (kept as fallback)
AUDIO_MODEL_CHECKPOINT = os.environ.get(
    "AUDIO_MODEL_CHECKPOINT",
    str(CHECKPOINTS_DIR / "AASIST.pth")
)

AVFF_MODEL_CHECKPOINT = os.environ.get(
    "AVFF_MODEL_CHECKPOINT",
    str(CHECKPOINTS_DIR / "fusion_best.safetensors")
)

# ── Image Detector Config ───────────────────────────────────────────────────
IMAGE_INPUT_SIZE = int(os.environ.get("IMAGE_INPUT_SIZE", "224"))
IMAGE_BATCH_SIZE = int(os.environ.get("IMAGE_BATCH_SIZE", "1"))

# ImageNet normalization (used by EfficientNet)
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

# ── Audio Detector Config ────────────────────────────────────────────────────
AUDIO_SAMPLE_RATE = int(os.environ.get("AUDIO_SAMPLE_RATE", "16000"))
AUDIO_WINDOW_SECONDS = float(os.environ.get("AUDIO_WINDOW_SECONDS", "4.0"))
AUDIO_OVERLAP_SECONDS = float(os.environ.get("AUDIO_OVERLAP_SECONDS", "1.0"))
AUDIO_MAX_DURATION = float(os.environ.get("AUDIO_MAX_DURATION", "120.0"))

# ── Video Detector Config ───────────────────────────────────────────────────
VIDEO_FPS = int(os.environ.get("VIDEO_FPS", "5"))
VIDEO_WINDOW_SECONDS = float(os.environ.get("VIDEO_WINDOW_SECONDS", "3.2"))
VIDEO_FRAMES_PER_WINDOW = int(os.environ.get("VIDEO_FRAMES_PER_WINDOW", "16"))
VIDEO_MAX_DURATION = float(os.environ.get("VIDEO_MAX_DURATION", "30.0"))
VIDEO_MIN_DURATION = float(os.environ.get("VIDEO_MIN_DURATION", "3.0"))

# Face detection
FACE_DETECTOR_BACKEND = os.environ.get("FACE_DETECTOR_BACKEND", "mediapipe")
FACE_MIN_CONFIDENCE = float(os.environ.get("FACE_MIN_CONFIDENCE", "0.5"))

# ── API Config ───────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = int(os.environ.get("MAX_FILE_SIZE_MB", "100"))
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
CORS_ORIGINS = os.environ.get(
    "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
).split(",")

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")


def get_device_info() -> dict:
    """Return device information for health checks and metadata."""
    info = {
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_memory_total"] = torch.cuda.get_device_properties(0).total_mem
    return info
