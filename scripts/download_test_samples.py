#!/usr/bin/env python3
"""
Download a small set of test images from the xhlulu/140k-real-and-fake-faces
dataset for demo/testing purposes.

These come from the SAME dataset the model was trained on, so predictions
will be reliable for demos.

Usage:
    pip install kagglehub
    python scripts/download_test_samples.py
"""

import shutil
import random
from pathlib import Path

try:
    import kagglehub
except ImportError:
    print("Install kagglehub first: pip install kagglehub")
    exit(1)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "test_samples"

NUM_SAMPLES = 50  # 50 real + 50 fake


def main():
    print("Downloading xhlulu/140k-real-and-fake-faces dataset...")
    raw_path = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
    print(f"Downloaded to: {raw_path}")

    raw = Path(raw_path)

    # Find real and fake directories
    real_dir = fake_dir = None
    for d in raw.rglob("*"):
        if d.is_dir():
            name = d.name.lower().rstrip("_")
            if name == "real" and not real_dir:
                real_dir = d
            elif name == "fake" and not fake_dir:
                fake_dir = d

    if not real_dir or not fake_dir:
        print(f"ERROR: Could not find real/fake dirs in {raw_path}")
        print("Contents:")
        for item in raw.rglob("*"):
            if item.is_dir():
                print(f"  DIR: {item}")
        exit(1)

    print(f"Real dir: {real_dir}")
    print(f"Fake dir: {fake_dir}")

    # Create output directories
    real_out = OUTPUT_DIR / "real"
    fake_out = OUTPUT_DIR / "fake"
    real_out.mkdir(parents=True, exist_ok=True)
    fake_out.mkdir(parents=True, exist_ok=True)

    # Pick random samples from REAL
    real_images = list(real_dir.glob("*.jpg")) + list(real_dir.glob("*.png"))
    random.shuffle(real_images)
    selected_real = real_images[:NUM_SAMPLES]

    print(f"\nCopying {NUM_SAMPLES} REAL images...")
    for i, img in enumerate(selected_real, 1):
        dest = real_out / f"real_{i}{img.suffix}"
        shutil.copy2(str(img), str(dest))
        print(f"  ✓ {dest.name}")

    # Pick random samples from FAKE
    fake_images = list(fake_dir.glob("*.jpg")) + list(fake_dir.glob("*.png"))
    random.shuffle(fake_images)
    selected_fake = fake_images[:NUM_SAMPLES]

    print(f"\nCopying {NUM_SAMPLES} FAKE images...")
    for i, img in enumerate(selected_fake, 1):
        dest = fake_out / f"fake_{i}{img.suffix}"
        shutil.copy2(str(img), str(dest))
        print(f"  ✓ {dest.name}")

    print(f"\n{'='*50}")
    print(f"Done! Test samples saved to:")
    print(f"  Real: {real_out}/")
    print(f"  Fake: {fake_out}/")
    print(f"\nTotal: {NUM_SAMPLES} real + {NUM_SAMPLES} fake = {NUM_SAMPLES*2} images")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
