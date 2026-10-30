"""
Fusion module — Evidence aggregation across modalities.

For MVP: transparent weighted average with configurable weights.
Prepared for future MLP/logistic regression meta-model.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EvidenceFusion:
    """
    Aggregates scores from multiple modalities into a final prediction.

    MVP Strategy: Weighted average of available modality scores.
    All individual scores remain visible alongside the fused score.

    Future: Can be replaced with a trained MLP or logistic regression
    using features like [visual_score, audio_score, av_score,
    temporal_statistics, quality_statistics].
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        threshold: float = 0.5,
    ):
        self.weights = weights or {
            "visual": 1.0,
            "audio": 1.0,
            "avff": 1.5,  # AVFF gets slightly higher weight when available
        }
        self.threshold = threshold

    def fuse(
        self,
        scores: Dict[str, Optional[float]],
    ) -> Dict[str, Any]:
        """
        Fuse scores from available modalities.

        Args:
            scores: Dict mapping modality names to scores (0-1).
                    None values indicate unavailable modalities.

        Returns:
            Dict with: fused_score, fused_label, confidence,
                       modality_contributions, method.
        """
        available = {
            k: v for k, v in scores.items()
            if v is not None
        }

        if not available:
            return {
                "fused_score": None,
                "fused_label": "unknown",
                "confidence": 0.0,
                "modality_contributions": {},
                "method": "none",
                "reason": "No modality scores available",
            }

        # Weighted average
        total_weight = 0.0
        weighted_sum = 0.0
        contributions = {}

        for modality, score in available.items():
            weight = self.weights.get(modality, 1.0)
            weighted_sum += score * weight
            total_weight += weight
            contributions[modality] = {
                "score": round(score, 4),
                "weight": weight,
                "weighted_score": round(score * weight, 4),
            }

        fused_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        fused_label = "fake" if fused_score > self.threshold else "real"
        confidence = fused_score if fused_label == "fake" else (1 - fused_score)

        return {
            "fused_score": round(fused_score, 4),
            "fused_label": fused_label,
            "confidence": round(confidence, 4),
            "modality_contributions": contributions,
            "method": "weighted_average",
            "threshold": self.threshold,
        }

    def metadata(self) -> Dict[str, Any]:
        return {
            "method": "weighted_average",
            "weights": self.weights,
            "threshold": self.threshold,
            "note": (
                "MVP fusion using transparent weighted average. "
                "Individual modality scores are always visible. "
                "No fusion weights are invented without justification."
            ),
        }
