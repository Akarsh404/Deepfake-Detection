"""
Image preprocessing for the deepfake detection pipeline.

Preserves the exact transforms from the original EfficientNet-B0 notebook:
    Resize(224, 224) → ToTensor → Normalize(ImageNet mean/std)
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app.config import IMAGE_INPUT_SIZE, IMAGE_MEAN, IMAGE_STD

logger = logging.getLogger(__name__)


def get_inference_transform(
    input_size: int = IMAGE_INPUT_SIZE,
) -> transforms.Compose:
    """
    Return the standard inference transform pipeline.
    Matches the training transforms used in the original notebook.
    """
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


def load_image(
    image_path: str,
    convert_rgb: bool = True,
) -> Image.Image:
    """
    Load an image from disk.

    Args:
        image_path: Path to the image file.
        convert_rgb: If True, convert to RGB (handles RGBA, grayscale, etc.)

    Returns:
        PIL Image in RGB mode.

    Raises:
        FileNotFoundError: If the image file doesn't exist.
        ValueError: If the file is not a valid image.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    try:
        img = Image.open(path)
        if convert_rgb:
            img = img.convert("RGB")
        return img
    except Exception as e:
        raise ValueError(f"Failed to load image '{image_path}': {e}") from e


def preprocess_image(
    image_path: str,
    transform: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """
    Load and preprocess an image for model inference.

    Args:
        image_path: Path to the image file.
        transform: Optional custom transform. Uses default if None.

    Returns:
        Preprocessed image tensor with batch dimension [1, C, H, W].
    """
    if transform is None:
        transform = get_inference_transform()

    img = load_image(image_path)
    tensor = transform(img)
    return tensor.unsqueeze(0)  # Add batch dimension


def denormalize_image(
    tensor: torch.Tensor,
    mean: list = IMAGE_MEAN,
    std: list = IMAGE_STD,
) -> np.ndarray:
    """
    Denormalize a tensor image back to [0, 1] range for visualization.

    Args:
        tensor: Normalized image tensor [C, H, W] or [1, C, H, W].
        mean: Normalization mean.
        std: Normalization std.

    Returns:
        Numpy array in [H, W, C] format, values in [0, 1].
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    tensor = tensor.clone().detach().cpu()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)

    tensor = torch.clamp(tensor, 0.0, 1.0)
    return tensor.permute(1, 2, 0).numpy()


def get_original_image_array(
    image_path: str,
    target_size: Tuple[int, int] = (IMAGE_INPUT_SIZE, IMAGE_INPUT_SIZE),
) -> np.ndarray:
    """
    Load and resize image to a numpy array in [0, 1] range.
    Used for Grad-CAM overlay visualization.

    Returns:
        Numpy array [H, W, 3] with values in [0, 1].
    """
    img = load_image(image_path)
    img = img.resize(target_size, Image.BILINEAR)
    return np.array(img, dtype=np.float32) / 255.0
