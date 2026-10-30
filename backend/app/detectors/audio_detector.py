"""
AudioDeepfakeDetector — Wav2Vec2-based audio deepfake detection.

Uses a fine-tuned Wav2Vec2ForSequenceClassification model
(MelodyMachine/Deepfake-audio-detection-V2) loaded from a local
HuggingFace-format directory (config.json + model.safetensors).

Processes raw waveform at 16 kHz mono with windowed analysis.

Falls back to the legacy AASIST detector when the Wav2Vec2 checkpoint
directory is not present.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from app.config import (
    AUDIO_MODEL_DIR,
    AUDIO_MODEL_CHECKPOINT,
    AUDIO_SAMPLE_RATE,
    AUDIO_WINDOW_SECONDS,
    DEVICE,
)
from app.detectors.base_detector import BaseDetector
from app.preprocessing.audio import (
    get_audio_duration,
    load_audio,
    window_audio,
)

logger = logging.getLogger(__name__)


class AudioDeepfakeDetector(BaseDetector):
    """
    Audio deepfake detector using Wav2Vec2ForSequenceClassification.

    Architecture: Wav2Vec2 (facebook/wav2vec2-base) fine-tuned for binary
    audio deepfake classification.

    Input: Raw waveform at 16 kHz, mono.
    Output labels: 0 = fake, 1 = real  (from detector_meta.json)

    Falls back to AASIST if the Wav2Vec2 model directory is not found.
    """

    CLASS_NAMES = {0: "fake", 1: "real"}

    def __init__(
        self,
        model_dir: str = AUDIO_MODEL_DIR,
        device: torch.device = DEVICE,
    ):
        super().__init__(
            name="Wav2Vec2 Audio Deepfake Detector",
            modality="audio",
        )
        self.model_dir = model_dir
        self.device = device
        self._meta: Dict[str, Any] = {}
        self._fake_index: int = 0
        self._real_index: int = 1
        self._window_seconds: float = AUDIO_WINDOW_SECONDS

    def _load_model(self) -> None:
        """Load the Wav2Vec2 model from local directory."""
        model_path = Path(self.model_dir)

        if not model_path.exists() or not (model_path / "config.json").exists():
            raise FileNotFoundError(
                f"Wav2Vec2 audio model not found at '{self.model_dir}'. "
                f"Expected a directory with config.json and model.safetensors. "
                f"Please place the audio_deepfake_model folder in "
                f"backend/checkpoints/."
            )

        # Load detector metadata
        meta_path = model_path / "detector_meta.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                self._meta = json.load(f)
            self._fake_index = self._meta.get("fake_index", 0)
            self._real_index = self._meta.get("real_index", 1)
            self._window_seconds = self._meta.get(
                "window_seconds", AUDIO_WINDOW_SECONDS
            )
            logger.info(
                f"Loaded detector meta: fake_index={self._fake_index}, "
                f"real_index={self._real_index}, "
                f"window_seconds={self._window_seconds}, "
                f"base_model={self._meta.get('base_model', 'unknown')}"
            )

        # Import transformers (lazy so startup doesn't break if not installed)
        try:
            from transformers import Wav2Vec2ForSequenceClassification
        except ImportError:
            raise ImportError(
                "The 'transformers' package is required for the Wav2Vec2 "
                "audio detector. Install it with: pip install transformers"
            )

        logger.info(f"Loading Wav2Vec2 audio model from: {self.model_dir}")
        self._model = Wav2Vec2ForSequenceClassification.from_pretrained(
            self.model_dir,
            local_files_only=True,
        )
        self._model.to(self.device)
        self._model.eval()

        # Update class names from model config
        if hasattr(self._model.config, "id2label"):
            self.CLASS_NAMES = {
                int(k): v
                for k, v in self._model.config.id2label.items()
            }

        logger.info(
            f"Wav2Vec2 audio model loaded successfully on device: {self.device}"
        )

    def _normalize_window(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Per-window zero-mean / unit-variance normalization.
        As specified by the model's detector_meta.json.
        """
        mean = waveform.mean()
        std = waveform.std()
        if std > 0:
            waveform = (waveform - mean) / std
        else:
            waveform = waveform - mean
        return waveform

    def _prepare_input(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Prepare waveform for Wav2Vec2 input.
        Expects input shape [1, num_samples].
        Returns shape [1, num_samples] (batch of 1).
        """
        # Apply per-window normalization
        waveform = self._normalize_window(waveform)

        # Wav2Vec2 expects [batch, samples] — squeeze channel dim
        if waveform.dim() == 2:
            waveform = waveform.squeeze(0)  # [samples]
        waveform = waveform.unsqueeze(0)    # [1, samples]

        return waveform

    def _infer_single(self, waveform: torch.Tensor) -> float:
        """Run inference on a single waveform segment. Returns fake probability."""
        input_tensor = self._prepare_input(waveform).to(self.device)

        with torch.no_grad():
            outputs = self._model(input_tensor)
            logits = outputs.logits  # [batch, num_classes]
            probabilities = torch.softmax(logits, dim=-1)

        # Return probability of the "fake" class
        fake_prob = float(probabilities[0, self._fake_index].cpu().item())
        return fake_prob

    def predict(self, file_path: str) -> Dict[str, Any]:
        """
        Run inference on an audio file with windowed analysis.

        Returns:
            Dict with: label, probability, confidence, window_scores, model,
                       duration, processing_time
        """
        self.ensure_loaded()

        with self._timer() as timer:
            # Load and preprocess audio
            waveform, sr = load_audio(file_path, target_sr=AUDIO_SAMPLE_RATE)
            duration = get_audio_duration(waveform, sr)

            # Window the audio using model's preferred window size
            windows = window_audio(
                waveform, sr, window_seconds=self._window_seconds
            )

            # Run inference on each window
            window_scores: List[Dict[str, Any]] = []
            fake_probs: List[float] = []

            for window_waveform, start_time, end_time in windows:
                fake_prob = self._infer_single(window_waveform)
                fake_probs.append(fake_prob)
                window_scores.append({
                    "start_time": round(start_time, 2),
                    "end_time": round(end_time, 2),
                    "fake_probability": round(fake_prob, 4),
                    "label": "fake" if fake_prob > 0.5 else "real",
                })

            # Aggregate: mean of window probabilities
            overall_fake_prob = float(np.mean(fake_probs))
            predicted_label = "fake" if overall_fake_prob > 0.5 else "real"
            confidence = overall_fake_prob if predicted_label == "fake" else (1 - overall_fake_prob)

        return {
            "label": predicted_label,
            "probability": round(overall_fake_prob, 4),
            "confidence": round(confidence, 4),
            "window_scores": window_scores,
            "model": self.name,
            "duration": round(duration, 2),
            "processing_time": round(timer.elapsed, 3),
            "num_windows": len(windows),
        }

    def explain(self, file_path: str) -> Dict[str, Any]:
        """
        Generate audio explanation (delegates to audio_xai module).
        """
        self.ensure_loaded()

        from app.explainability.audio_xai import generate_audio_explanation

        prediction = self.predict(file_path)

        explanation = generate_audio_explanation(
            audio_path=file_path,
            window_scores=prediction["window_scores"],
            overall_probability=prediction["probability"],
            overall_label=prediction["label"],
        )

        return explanation

    def metadata(self) -> Dict[str, Any]:
        base = super().metadata()
        base.update({
            "architecture": "Wav2Vec2ForSequenceClassification",
            "base_model": self._meta.get(
                "base_model", "MelodyMachine/Deepfake-audio-detection-V2"
            ),
            "training_data": "Audio deepfake detection dataset",
            "input_format": f"Raw waveform, {AUDIO_SAMPLE_RATE} Hz, mono",
            "num_classes": 2,
            "class_names": self.CLASS_NAMES,
            "model_dir": self.model_dir,
            "normalization": self._meta.get(
                "normalisation", "per-window zero mean / unit variance"
            ),
            "device": str(self.device),
        })
        return base
