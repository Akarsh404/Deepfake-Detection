"""
Face detection and cropping for video deepfake detection.

Supports multiple backends with automatic fallback:
  1. MediaPipe Tasks API (mediapipe >= 1.0)
  2. MediaPipe Solutions API (mediapipe < 1.0, legacy)
  3. OpenCV FaceDetectorYN / YuNet (OpenCV 5.x)
  4. OpenCV Haar Cascade (OpenCV 4.x)
  5. Full-frame fallback (no face detection)
"""

import logging
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.config import FACE_MIN_CONFIDENCE

logger = logging.getLogger(__name__)

_detector = None
_backend = None


# ── MediaPipe Tasks API (>= 1.0) ────────────────────────────────

def _init_mediapipe_tasks():
    """Initialize face detection using MediaPipe Tasks API (>= 1.0)."""
    global _detector, _backend
    try:
        from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
        from mediapipe.tasks.python import BaseOptions
        from app.config import CHECKPOINTS_DIR
        import urllib.request

        model_path = CHECKPOINTS_DIR / "blaze_face_short_range.tflite"

        # Download model if not present
        if not model_path.exists():
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "face_detector/blaze_face_short_range/float16/latest/"
                "blaze_face_short_range.tflite"
            )
            logger.info("Downloading MediaPipe face detection model...")
            urllib.request.urlretrieve(url, str(model_path))
            logger.info(f"Face detection model saved to {model_path}")

        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=FACE_MIN_CONFIDENCE,
        )
        _detector = FaceDetector.create_from_options(options)
        _backend = "mediapipe_tasks"
        logger.info("Face detection initialized with MediaPipe Tasks API")

    except Exception as e:
        logger.warning(f"MediaPipe Tasks API init failed: {e}")
        raise


def _init_mediapipe_legacy():
    """Initialize face detection using legacy MediaPipe Solutions API (< 1.0)."""
    global _detector, _backend
    try:
        import mediapipe as mp
        _detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=FACE_MIN_CONFIDENCE,
        )
        _backend = "mediapipe_legacy"
        logger.info("Face detection initialized with MediaPipe Solutions (legacy)")
    except Exception as e:
        logger.warning(f"MediaPipe legacy init failed: {e}")
        raise


def _init_mediapipe():
    """Try MediaPipe — new Tasks API first, then legacy Solutions."""
    try:
        _init_mediapipe_tasks()
        return
    except Exception:
        pass

    try:
        _init_mediapipe_legacy()
        return
    except Exception:
        pass

    logger.warning("MediaPipe not available, falling back to OpenCV")
    _init_opencv()


# ── OpenCV backends ──────────────────────────────────────────────

def _init_opencv():
    """Initialize OpenCV face detection (supports both 4.x and 5.x)."""
    global _detector, _backend

    # Try OpenCV 5.x FaceDetectorYN
    if hasattr(cv2, "FaceDetectorYN"):
        try:
            _detector = cv2.FaceDetectorYN_create("", "", (320, 320), FACE_MIN_CONFIDENCE)
            _backend = "opencv_yunet"
            logger.info("Face detection initialized with OpenCV FaceDetectorYN (YuNet)")
            return
        except cv2.error:
            try:
                _download_and_init_yunet()
                return
            except Exception as e:
                logger.warning(f"YuNet init failed: {e}")

    # Try OpenCV 4.x CascadeClassifier
    if hasattr(cv2, "CascadeClassifier"):
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            _detector = cv2.CascadeClassifier(cascade_path)
            _backend = "opencv_haar"
            logger.info("Face detection initialized with OpenCV Haar Cascade")
            return
        except Exception as e:
            logger.warning(f"Haar Cascade init failed: {e}")

    # No detector available
    _detector = "none"
    _backend = "none"
    logger.warning(
        "No face detection backend available. Video analysis will "
        "process full frames instead of cropped faces."
    )


def _download_and_init_yunet():
    """Download the YuNet ONNX model and initialize FaceDetectorYN."""
    global _detector, _backend
    import urllib.request
    from app.config import CHECKPOINTS_DIR

    model_path = CHECKPOINTS_DIR / "face_detection_yunet_2023mar.onnx"
    if not model_path.exists():
        url = (
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        )
        logger.info(f"Downloading YuNet face detection model...")
        urllib.request.urlretrieve(url, str(model_path))
        logger.info(f"YuNet model saved to {model_path}")

    _detector = cv2.FaceDetectorYN_create(
        str(model_path), "", (320, 320), FACE_MIN_CONFIDENCE,
    )
    _backend = "opencv_yunet"
    logger.info("Face detection initialized with OpenCV FaceDetectorYN (YuNet)")


# ── Detector initialization ─────────────────────────────────────

def _ensure_detector():
    """Lazy-initialize the face detector."""
    global _detector
    if _detector is None:
        _init_mediapipe()


# ── Detection dispatch ───────────────────────────────────────────

def detect_faces(
    frame: np.ndarray,
) -> List[Tuple[int, int, int, int]]:
    """
    Detect faces in a frame.

    Args:
        frame: BGR image (OpenCV format).

    Returns:
        List of (x, y, w, h) bounding boxes, sorted by area (largest first).
    """
    _ensure_detector()

    if _backend == "mediapipe_tasks":
        return _detect_mediapipe_tasks(frame)
    elif _backend == "mediapipe_legacy":
        return _detect_mediapipe_legacy(frame)
    elif _backend == "opencv_yunet":
        return _detect_yunet(frame)
    elif _backend == "opencv_haar":
        return _detect_haar(frame)
    else:
        # No detector — return full frame as a single "face"
        h, w = frame.shape[:2]
        return [(0, 0, w, h)]


def _detect_mediapipe_tasks(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect faces using MediaPipe Tasks API (>= 1.0)."""
    import mediapipe as mp

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = _detector.detect(mp_image)

    boxes = []
    h, w = frame.shape[:2]
    for detection in result.detections:
        bbox = detection.bounding_box
        x = max(0, bbox.origin_x)
        y = max(0, bbox.origin_y)
        bw = min(bbox.width, w - x)
        bh = min(bbox.height, h - y)
        if bw > 0 and bh > 0:
            boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def _detect_mediapipe_legacy(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect faces using MediaPipe Solutions (legacy < 1.0)."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = _detector.process(rgb_frame)

    boxes = []
    if results.detections:
        h, w = frame.shape[:2]
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            x = max(0, int(bbox.xmin * w))
            y = max(0, int(bbox.ymin * h))
            bw = min(int(bbox.width * w), w - x)
            bh = min(int(bbox.height * h), h - y)
            if bw > 0 and bh > 0:
                boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def _detect_yunet(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect faces using OpenCV FaceDetectorYN (YuNet, OpenCV 5.x)."""
    h, w = frame.shape[:2]
    _detector.setInputSize((w, h))

    _, faces = _detector.detect(frame)

    boxes = []
    if faces is not None:
        for face in faces:
            x = max(0, int(face[0]))
            y = max(0, int(face[1]))
            bw = min(int(face[2]), w - x)
            bh = min(int(face[3]), h - y)
            if bw > 0 and bh > 0:
                boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def _detect_haar(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect faces using OpenCV Haar Cascade (OpenCV 4.x)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    boxes = [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


# ── Face cropping utilities ──────────────────────────────────────

def crop_face(
    frame: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    target_size: Tuple[int, int] = (224, 224),
    margin: float = 0.3,
) -> Optional[np.ndarray]:
    """
    Crop and resize a face from a frame.

    Args:
        frame: BGR image.
        bbox: (x, y, w, h) bounding box. If None, auto-detect largest face.
        target_size: Output size (width, height).
        margin: Extra margin around the face (proportion of face size).

    Returns:
        Cropped and resized face image, or None if no face found.
    """
    if bbox is None:
        faces = detect_faces(frame)
        if not faces:
            return None
        bbox = faces[0]  # Largest face

    x, y, w, h = bbox
    img_h, img_w = frame.shape[:2]

    # Add margin
    margin_w = int(w * margin)
    margin_h = int(h * margin)
    x1 = max(0, x - margin_w)
    y1 = max(0, y - margin_h)
    x2 = min(img_w, x + w + margin_w)
    y2 = min(img_h, y + h + margin_h)

    face_crop = frame[y1:y2, x1:x2]

    if face_crop.size == 0:
        return None

    face_resized = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_LINEAR)
    return face_resized


def extract_face_crops(
    frames: List[np.ndarray],
    target_size: Tuple[int, int] = (224, 224),
) -> List[Optional[np.ndarray]]:
    """
    Extract face crops from a list of frames.

    Returns list of face crops (or None for frames with no face detected).
    """
    crops = []
    for frame in frames:
        crop = crop_face(frame, target_size=target_size)
        crops.append(crop)
    return crops
