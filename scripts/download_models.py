#!/usr/bin/env python3
"""
Download model checkpoints for the Deepfake Detection System.

Downloads:
    1. AASIST pretrained weights (ASVspoof 2019 LA)
    2. Instructions for EfficientNet image model checkpoint

Usage:
    python scripts/download_models.py
"""

import os
import sys
import logging
from pathlib import Path

import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Resolve paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
CHECKPOINTS_DIR = PROJECT_DIR / "backend" / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path, description: str = ""):
    """Download a file with progress bar."""
    if dest.exists():
        logger.info(f"  ✓ Already exists: {dest.name}")
        return True

    logger.info(f"  Downloading {description or dest.name}...")

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))

        with open(dest, "wb") as f:
            with tqdm(total=total, unit="B", unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

        logger.info(f"  ✓ Downloaded: {dest.name}")
        return True

    except Exception as e:
        logger.error(f"  ✗ Download failed: {e}")
        dest.unlink(missing_ok=True)
        return False


def download_aasist():
    """Download AASIST pretrained weights."""
    logger.info("\n[1/2] AASIST Audio Model")
    logger.info("=" * 50)

    dest = CHECKPOINTS_DIR / "AASIST.pth"

    # Try official GitHub release
    urls = [
        "https://github.com/clovaai/aasist/releases/download/v1.0/AASIST.pth",
        # Fallback URLs can be added here
    ]

    for url in urls:
        if download_file(url, dest, "AASIST pretrained weights"):
            return True

    logger.warning(
        "  ⚠ Could not auto-download AASIST weights.\n"
        "  Please manually download from:\n"
        "    https://github.com/clovaai/aasist\n"
        "  And place the file at:\n"
        f"    {dest}"
    )
    return False


def check_image_model():
    """Check for / provide instructions for image model checkpoint."""
    logger.info("\n[2/2] EfficientNet-B0 Image Model")
    logger.info("=" * 50)

    dest = CHECKPOINTS_DIR / "efficientnet_deepfake.pth"

    if dest.exists():
        logger.info(f"  ✓ Checkpoint exists: {dest.name}")
        return True

    logger.info(
        "  ⚠ Image model checkpoint not found.\n"
        "  To create one, either:\n"
        "    a) Run the training notebook:\n"
        "       notebooks/Image_Deepfake_Detection-2.ipynb\n"
        "       Then copy the saved weights to:\n"
        f"       {dest}\n"
        "    b) Run the training script:\n"
        "       python scripts/train_image_model.py\n"
    )
    return False


def main():
    logger.info("=" * 60)
    logger.info("  DeepFake Forensics — Model Download")
    logger.info("=" * 60)
    logger.info(f"Checkpoint directory: {CHECKPOINTS_DIR}")

    results = {}
    results["aasist"] = download_aasist()
    results["image"] = check_image_model()

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("  Summary")
    logger.info("=" * 60)
    for name, ok in results.items():
        status = "✓ Ready" if ok else "✗ Missing"
        logger.info(f"  {name:20s} {status}")

    all_ready = all(results.values())
    if all_ready:
        logger.info("\n✓ All models ready!")
    else:
        logger.info(
            "\n⚠ Some models are missing. The system will report clear "
            "errors for any detector whose checkpoint is unavailable."
        )

    return 0 if all_ready else 1


if __name__ == "__main__":
    sys.exit(main())
