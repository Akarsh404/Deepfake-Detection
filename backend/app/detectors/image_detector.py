"""
ImageDeepfakeDetector — EfficientNet-B0 based image deepfake detection.

Extracted from the original notebook. Uses pretrained checkpoint for inference.
Fails explicitly if checkpoint is not found — no silent fallback to random weights.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet

from app.config import (
    DEVICE,
    IMAGE_MODEL_CHECKPOINT,
)
from app.detectors.base_detector import BaseDetector
from app.explainability.image_xai import generate_gradcam
from app.preprocessing.image import preprocess_image

logger = logging.getLogger(__name__)


class ImageDeepfakeDetector(BaseDetector):
    """
    Image deepfake detector using EfficientNet-B0.

    Architecture: EfficientNet-B0 pretrained on ImageNet, with final FC layer
    replaced by Linear(in_features, 2) for binary classification.
        Class 0 = Real
        Class 1 = Fake

    Checkpoint: efficientnet_deepfake.pth (state_dict format)
    """

    # ImageFolder sorts alphabetically: fake=0, real=1
    CLASS_NAMES = {0: "fake", 1: "real"}

    def __init__(
        self,
        checkpoint_path: str = IMAGE_MODEL_CHECKPOINT,
        device: torch.device = DEVICE,
    ):
        super().__init__(
            name="EfficientNet-B0 Image Deepfake Detector",
            modality="image",
        )
        self.checkpoint_path = checkpoint_path
        self.device = device

    def _build_model(self) -> nn.Module:
        """Build the EfficientNet-B0 model architecture (matches training code)."""
        # Use from_name to avoid downloading pretrained weights at inference time
        # The checkpoint already contains fine-tuned weights
        model = EfficientNet.from_name("efficientnet-b0")
        model._fc = nn.Linear(model._fc.in_features, 2)
        return model

    def _load_model(self) -> None:
        """
        Load the model and checkpoint.
        Raises FileNotFoundError if checkpoint is missing.
        """
        ckpt_path = Path(self.checkpoint_path)

        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Image model checkpoint not found at '{self.checkpoint_path}'. "
                f"Please either:\n"
                f"  1. Place a trained checkpoint at this path, or\n"
                f"  2. Run 'python scripts/train_image_model.py' to train one, or\n"
                f"  3. Run 'python scripts/download_models.py' to download one.\n"
                f"The system will NOT use random/untrained weights."
            )

        self._model = self._build_model()

        # Load checkpoint
        logger.info(f"Loading image model checkpoint from: {self.checkpoint_path}")
        state_dict = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        self._model.load_state_dict(state_dict)
        self._model.to(self.device)
        self._model.eval()

        logger.info(
            f"Image model loaded successfully on device: {self.device}"
        )

    def predict(self, file_path: str) -> Dict[str, Any]:
        """
        Run inference on a single image.

        Args:
            file_path: Path to the image file.

        Returns:
            Dict with: label, probability, confidence, model, processing_time
        """
        self.ensure_loaded()

        with self._timer() as timer:
            # Preprocess
            input_tensor = preprocess_image(file_path).to(self.device)

            # Inference
            with torch.no_grad():
                outputs = self._model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)

            probs = probabilities.squeeze(0).cpu().numpy()
            predicted_class = int(probs.argmax())
            fake_probability = float(probs[0])  # class 0 = fake
            confidence = float(probs[predicted_class])

        return {
            "label": self.CLASS_NAMES[predicted_class],
            "probability": round(fake_probability, 4),
            "confidence": round(confidence, 4),
            "model": self.name,
            "processing_time": round(timer.elapsed, 3),
            "class_probabilities": {
                "fake": round(float(probs[0]), 4),
                "real": round(float(probs[1]), 4),
            },
        }

    def explain(self, file_path: str) -> Dict[str, Any]:
        """
        Generate Grad-CAM explanation for the image.

        Args:
            file_path: Path to the image file.

        Returns:
            Dict with: heatmap_path, overlay_path, original_path,
                       target_class, class_label, description
        """
        self.ensure_loaded()

        # First predict to determine target class
        prediction = self.predict(file_path)
        target_class = 1 if prediction["label"] == "fake" else 0

        # Generate Grad-CAM
        explanation = generate_gradcam(
            model=self._model,
            image_path=file_path,
            target_class=target_class,
            device=self.device,
        )

        return explanation

    def metadata(self) -> Dict[str, Any]:
        """Return model metadata."""
        base = super().metadata()
        base.update({
            "architecture": "EfficientNet-B0",
            "num_classes": 2,
            "class_names": self.CLASS_NAMES,
            "input_size": 224,
            "checkpoint_path": self.checkpoint_path,
            "device": str(self.device),
        })
        return base
