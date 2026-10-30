"""API route definitions for the Deepfake Detection System."""

import logging
import uuid
import shutil
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    TEMP_DIR,
)
from app.schemas.responses import (
    AudioAnalysisResult,
    ErrorResponse,
    HealthResponse,
    ImageAnalysisResult,
    VideoAnalysisResult,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_detectors():
    """Get detector instances from main module (supports background init)."""
    from app import main as _main
    return _main._image_detector, _main._audio_detector, _main._video_detector


def _validate_file_extension(filename: str, allowed: set) -> str:
    """Validate file extension and return the extension."""
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed))}"
        )
    return ext


async def _save_upload(upload: UploadFile, request_id: str) -> str:
    """Save uploaded file to temp directory. Returns file path."""
    ext = Path(upload.filename or "file").suffix.lower()
    temp_path = TEMP_DIR / f"{request_id}{ext}"

    try:
        with open(temp_path, "wb") as f:
            content = await upload.read()
            if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large. Maximum size: {MAX_FILE_SIZE_MB} MB"
                )
            f.write(content)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {e}")

    return str(temp_path)


def _cleanup(path: str):
    """Remove temporary file."""
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:
        pass


@router.post("/analyze/image", response_model=ImageAnalysisResult)
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyze an uploaded image for deepfake detection.

    Returns prediction with confidence and Grad-CAM explanation.
    """
    request_id = str(uuid.uuid4())[:12]
    temp_path = None

    try:
        _validate_file_extension(file.filename or "", ALLOWED_IMAGE_EXTENSIONS)
        temp_path = await _save_upload(file, request_id)

        image_det, _, _ = _get_detectors()
        if image_det is None:
            raise HTTPException(
                status_code=503,
                detail="Image detector not available. Check model checkpoints."
            )

        # Predict
        prediction = image_det.predict(temp_path)

        # Explain
        explanation = None
        try:
            explanation = image_det.explain(temp_path)
        except Exception as e:
            logger.warning(f"[{request_id}] Image explanation failed: {e}")

        return ImageAnalysisResult(
            request_id=request_id,
            prediction=prediction,
            explanation=explanation,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Image analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path:
            _cleanup(temp_path)


@router.post("/analyze/audio", response_model=AudioAnalysisResult)
async def analyze_audio(file: UploadFile = File(...)):
    """
    Analyze an uploaded audio file for deepfake detection.

    Returns prediction with per-window scores and spectrogram explanation.
    """
    request_id = str(uuid.uuid4())[:12]
    temp_path = None

    try:
        _validate_file_extension(file.filename or "", ALLOWED_AUDIO_EXTENSIONS)
        temp_path = await _save_upload(file, request_id)

        _, audio_det, _ = _get_detectors()
        if audio_det is None:
            raise HTTPException(
                status_code=503,
                detail="Audio detector not available. Check model checkpoints."
            )

        prediction = audio_det.predict(temp_path)

        explanation = None
        try:
            explanation = audio_det.explain(temp_path)
        except Exception as e:
            logger.warning(f"[{request_id}] Audio explanation failed: {e}")

        return AudioAnalysisResult(
            request_id=request_id,
            prediction=prediction,
            explanation=explanation,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Audio analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path:
            _cleanup(temp_path)


@router.post("/analyze/video", response_model=VideoAnalysisResult)
async def analyze_video(file: UploadFile = File(...)):
    """
    Analyze an uploaded video for multimodal deepfake detection.

    Returns prediction with visual, audio, and combined evidence.
    """
    request_id = str(uuid.uuid4())[:12]
    temp_path = None

    try:
        _validate_file_extension(file.filename or "", ALLOWED_VIDEO_EXTENSIONS)
        temp_path = await _save_upload(file, request_id)

        _, _, video_det = _get_detectors()
        if video_det is None:
            raise HTTPException(
                status_code=503,
                detail="Video detector not available. Check model checkpoints."
            )

        prediction = video_det.predict(temp_path)

        explanation = None
        try:
            explanation = video_det.explain(temp_path)
        except Exception as e:
            logger.warning(f"[{request_id}] Video explanation failed: {e}")

        return VideoAnalysisResult(
            request_id=request_id,
            prediction=prediction,
            explanation=explanation,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Video analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path:
            _cleanup(temp_path)


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """System health check — reports device info and detector status."""
    from app.config import get_device_info

    image_det, audio_det, video_det = _get_detectors()
    detectors = {}
    for name, det in [
        ("image", image_det),
        ("audio", audio_det),
        ("video", video_det),
    ]:
        if det is not None:
            detectors[name] = det.metadata()
        else:
            detectors[name] = {"loaded": False, "load_error": "Not initialized"}

    return HealthResponse(
        status="ok",
        device=get_device_info(),
        detectors=detectors,
    )
