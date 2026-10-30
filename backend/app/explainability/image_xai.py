"""
Image Explainability (XAI) — Grad-CAM for EfficientNet-B0 deepfake detection.

Uses pytorch_grad_cam to generate visual attention heatmaps.
Language is carefully phrased as "model-highlighted regions" NOT "proof".
"""

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from app.config import STATIC_DIR, IMAGE_INPUT_SIZE
from app.preprocessing.image import (
    get_original_image_array,
    preprocess_image,
)

logger = logging.getLogger(__name__)

# Directory for XAI outputs
XAI_IMAGE_DIR = STATIC_DIR / "xai" / "image"
XAI_IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def generate_gradcam(
    model: torch.nn.Module,
    image_path: str,
    target_class: int,
    target_layer: Optional[torch.nn.Module] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    Generate Grad-CAM heatmap and overlay for a given image.

    Args:
        model: The EfficientNet-B0 model.
        image_path: Path to the input image.
        target_class: Class index to explain (0=Real, 1=Fake).
        target_layer: Target layer for Grad-CAM. If None, uses last block.
        device: Torch device.

    Returns:
        Dict with:
            - heatmap_path: path to the raw heatmap image
            - overlay_path: path to the overlay image (original + heatmap)
            - original_path: path to a copy of the original (resized) image
            - target_class: int
            - class_label: str
            - description: str (carefully phrased)
    """
    model.eval()

    # Determine target layer
    if target_layer is None:
        # For EfficientNet from efficientnet_pytorch, use last block
        if hasattr(model, "_blocks"):
            target_layer = model._blocks[-1]
        else:
            raise ValueError(
                "Cannot auto-detect target layer. "
                "Please provide target_layer explicitly."
            )

    # Preprocess image
    input_tensor = preprocess_image(image_path).to(device)

    # Get original image for overlay
    rgb_img = get_original_image_array(
        image_path,
        target_size=(IMAGE_INPUT_SIZE, IMAGE_INPUT_SIZE),
    )

    # Generate Grad-CAM
    targets = [ClassifierOutputTarget(target_class)]

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]  # Take first (only) image

    # Create overlay
    overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    # Save outputs
    result_id = str(uuid.uuid4())[:8]
    class_label = "fake" if target_class == 1 else "real"

    heatmap_filename = f"heatmap_{result_id}.png"
    overlay_filename = f"overlay_{result_id}.png"
    original_filename = f"original_{result_id}.png"

    heatmap_path = XAI_IMAGE_DIR / heatmap_filename
    overlay_path = XAI_IMAGE_DIR / overlay_filename
    original_path = XAI_IMAGE_DIR / original_filename

    # Save heatmap (colormap applied)
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    cv2.imwrite(str(heatmap_path), cv2.cvtColor(heatmap_colored, cv2.COLOR_RGB2BGR))

    # Save overlay
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    # Save original (resized)
    original_uint8 = np.uint8(rgb_img * 255)
    cv2.imwrite(str(original_path), cv2.cvtColor(original_uint8, cv2.COLOR_RGB2BGR))

    # Descriptive text — careful phrasing (NOT "proof")
    if target_class == 1:
        description = (
            "The Grad-CAM heatmap highlights regions that the model focuses on "
            "when predicting this image as potentially manipulated. "
            "Warmer (red/yellow) areas indicate higher model attention. "
            "These are model-highlighted regions of interest, not definitive "
            "proof of manipulation."
        )
    else:
        description = (
            "The Grad-CAM heatmap highlights regions the model considers "
            "consistent with an authentic image. Warmer areas indicate "
            "higher model attention for the 'real' classification. "
            "This represents the model's attention pattern, not a guarantee "
            "of authenticity."
        )

    return {
        "heatmap_path": f"/static/xai/image/{heatmap_filename}",
        "overlay_path": f"/static/xai/image/{overlay_filename}",
        "original_path": f"/static/xai/image/{original_filename}",
        "target_class": target_class,
        "class_label": class_label,
        "description": description,
    }
