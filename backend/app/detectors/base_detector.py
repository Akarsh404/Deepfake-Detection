"""
BaseDetector — Abstract base class for all deepfake detectors.

All detector implementations must subclass this and provide:
    - predict(file_path) → structured prediction dict
    - explain(file_path) → structured explanation dict
    - metadata() → model metadata dict
    - is_loaded() → bool
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import time
import logging

logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    """
    Abstract base class defining the detector interface.

    Subclasses: ImageDeepfakeDetector, AudioDeepfakeDetector, AVFFVideoDetector
    """

    def __init__(self, name: str, modality: str):
        self.name = name
        self.modality = modality
        self._model = None
        self._loaded = False
        self._load_error: Optional[str] = None

    @abstractmethod
    def _load_model(self) -> None:
        """
        Load the model and checkpoint.
        Must set self._model and self._loaded.
        If loading fails, must set self._load_error with a clear reason
        and raise an exception.
        """
        pass

    def ensure_loaded(self) -> None:
        """Lazy-load the model on first use. Raises RuntimeError if loading fails."""
        if self._loaded:
            return
        if self._load_error is not None:
            raise RuntimeError(
                f"[{self.name}] Model previously failed to load: {self._load_error}"
            )
        try:
            logger.info(f"[{self.name}] Loading model...")
            self._load_model()
            self._loaded = True
            logger.info(f"[{self.name}] Model loaded successfully.")
        except Exception as e:
            self._load_error = str(e)
            logger.error(f"[{self.name}] Failed to load model: {e}")
            raise RuntimeError(
                f"[{self.name}] Failed to load model: {e}"
            ) from e

    @abstractmethod
    def predict(self, file_path: str) -> Dict[str, Any]:
        """
        Run inference on the given file.

        Returns a dict with at minimum:
            - label: str ("real" or "fake")
            - probability: float (probability of being fake, 0-1)
            - confidence: float (max class probability, 0-1)
            - model: str (model name)
            - processing_time: float (seconds)
        """
        pass

    @abstractmethod
    def explain(self, file_path: str) -> Dict[str, Any]:
        """
        Generate explainability outputs for the given file.

        Returns a dict whose contents vary by modality.
        """
        pass

    def metadata(self) -> Dict[str, Any]:
        """Return model metadata."""
        return {
            "name": self.name,
            "modality": self.modality,
            "loaded": self._loaded,
            "load_error": self._load_error,
        }

    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready for inference."""
        return self._loaded

    @staticmethod
    def _timer():
        """Return a context-manager-like timer for measuring processing time."""
        return _Timer()


class _Timer:
    """Simple timer for measuring processing time."""

    def __init__(self):
        self.start_time = None
        self.elapsed = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
