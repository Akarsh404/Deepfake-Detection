"""
FastAPI application entry point for the Deepfake Detection System.

Run with: uvicorn app.main:app --reload
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import CORS_ORIGINS, LOG_LEVEL, STATIC_DIR

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ── Detector instances (lazy-loaded) ────────────────────────────────────────
_image_detector = None
_audio_detector = None
_video_detector = None


def _init_detectors():
    """
    Initialize detector instances. Each detector loads lazily on first use.
    If a checkpoint is missing, the detector reports the error clearly
    but does NOT crash the entire server.
    """
    global _image_detector, _audio_detector, _video_detector

    # Pre-warm matplotlib font cache (blocks on first import)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        logger.info("Matplotlib initialized")
    except Exception:
        pass

    # Image detector
    try:
        from app.detectors.image_detector import ImageDeepfakeDetector
        _image_detector = ImageDeepfakeDetector()
        logger.info("Image detector initialized (lazy-load on first request)")
    except Exception as e:
        logger.error(f"Image detector initialization failed: {e}")
        _image_detector = None

    # Audio detector
    try:
        from app.detectors.audio_detector import AudioDeepfakeDetector
        _audio_detector = AudioDeepfakeDetector()
        logger.info("Audio detector initialized (lazy-load on first request)")
    except Exception as e:
        logger.error(f"Audio detector initialization failed: {e}")
        _audio_detector = None

    # Video detector
    try:
        from app.detectors.avff_detector import AVFFVideoDetector
        _video_detector = AVFFVideoDetector()
        logger.info("Video detector initialized (lazy-load on first request)")
    except Exception as e:
        logger.error(f"Video detector initialization failed: {e}")
        _video_detector = None

    logger.info("Detector initialization complete.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize detectors on startup in background."""
    import threading

    logger.info("=" * 60)
    logger.info("DeepFake Forensics — Starting up...")
    logger.info("=" * 60)

    # Run heavy initialization in background thread so server starts fast
    init_thread = threading.Thread(target=_init_detectors, daemon=True)
    init_thread.start()

    from app.config import get_device_info
    device_info = get_device_info()
    logger.info(f"Device: {device_info['device']}")
    logger.info(f"CUDA available: {device_info['cuda_available']}")
    logger.info("Server accepting requests (detectors loading in background)...")
    logger.info("=" * 60)

    yield

    # Cleanup on shutdown
    logger.info("Shutting down...")


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DeepFake Forensics API",
    description=(
        "Multimodal deepfake detection with explainable AI. "
        "Supports image, audio, and video analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files (XAI outputs)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Routes
from app.api.routes import router
app.include_router(router, prefix="/api")


@app.get("/")
async def root():
    return {
        "name": "DeepFake Forensics API",
        "version": "1.0.0",
        "description": "Multimodal and Explainable Deepfake Detection",
        "docs": "/docs",
        "health": "/api/health",
    }
