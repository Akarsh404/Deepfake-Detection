"""Pydantic response schemas for the Deepfake Detection API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ClassProbabilities(BaseModel):
    real: float = Field(..., ge=0, le=1)
    fake: float = Field(..., ge=0, le=1)


class ImageExplanation(BaseModel):
    heatmap_path: str
    overlay_path: str
    original_path: str
    target_class: int
    class_label: str
    description: str


class ImageAnalysisResult(BaseModel):
    request_id: str
    status: str = "success"
    modality: str = "image"
    prediction: Dict[str, Any] = Field(
        ...,
        description="label, probability, confidence, model, processing_time, class_probabilities"
    )
    explanation: Optional[ImageExplanation] = None
    error: Optional[str] = None


class WindowScore(BaseModel):
    start_time: float
    end_time: float
    fake_probability: float
    label: str


class SuspiciousInterval(BaseModel):
    start_time: float
    end_time: float
    avg_probability: float


class AudioExplanation(BaseModel):
    spectrogram_path: Optional[str] = None
    attribution_path: Optional[str] = None
    window_scores: List[Dict[str, Any]] = []
    suspicious_intervals: List[Dict[str, Any]] = []
    description: str = ""


class AudioAnalysisResult(BaseModel):
    request_id: str
    status: str = "success"
    modality: str = "audio"
    prediction: Dict[str, Any] = Field(
        ...,
        description="label, probability, confidence, window_scores, model, duration, processing_time"
    )
    explanation: Optional[AudioExplanation] = None
    error: Optional[str] = None


class FrameExplanation(BaseModel):
    timestamp: float
    fake_probability: float
    original_path: str
    overlay_path: str
    heatmap_path: str
    full_frame_path: Optional[str] = None


class VideoExplanation(BaseModel):
    frame_explanations: List[Dict[str, Any]] = []
    temporal_graph_path: Optional[str] = None
    audio_explanation: Optional[Dict[str, Any]] = None
    description: str = ""
    analysis_type: str = ""


class VideoAnalysisResult(BaseModel):
    request_id: str
    status: str = "success"
    modality: str = "video"
    prediction: Dict[str, Any] = Field(
        ...,
        description="label, probability, confidence, visual_score, audio_score, av_score, etc."
    )
    explanation: Optional[VideoExplanation] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    device: Dict[str, Any]
    detectors: Dict[str, Dict[str, Any]]
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    request_id: str
    status: str = "error"
    error: str
    detail: Optional[str] = None
