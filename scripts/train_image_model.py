#!/usr/bin/env python3
"""
Train the EfficientNet-B0 Image Deepfake Detector.

Reproduces the training from the original notebook, adapted for
command-line usage with configurable parameters.

Usage:
    python scripts/train_image_model.py --data-dir /path/to/dataset --epochs 5
    
Dataset format:
    data_dir/
        train/
            real/   (JPEG/PNG images)
            fake/   (JPEG/PNG images)
        test/
            real/
            fake/

If no dataset is provided, downloads the 140k Real and Fake Faces dataset
from Kaggle (requires kagglehub).
"""

import argparse
import os
import sys
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from efficientnet_pytorch import EfficientNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
CHECKPOINTS_DIR = PROJECT_DIR / "backend" / "checkpoints"


def build_model(num_classes=2):
    """Build EfficientNet-B0 model (matches notebook architecture exactly)."""
    model = EfficientNet.from_pretrained("efficientnet-b0")
    model._fc = nn.Linear(model._fc.in_features, num_classes)
    return model


def get_transforms(input_size=224):
    """Get train and test transforms with strong augmentation for robustness."""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_transform, test_transform


def prepare_kaggle_dataset(target_dir, num_samples=20000):
    """Download and prepare the Kaggle dataset with num_samples per class."""
    try:
        import kagglehub
        raw_path = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
        logger.info(f"Downloaded to: {raw_path}")

        import shutil
        import random

        target = Path(target_dir)
        for split in ["train", "test"]:
            for cls in ["real", "fake"]:
                (target / split / cls).mkdir(parents=True, exist_ok=True)

        # Find real and fake dirs
        raw = Path(raw_path)
        real_dir = None
        fake_dir = None
        for d in raw.rglob("*"):
            if d.is_dir() and d.name.lower() in ("real", "real_"):
                real_dir = d
            elif d.is_dir() and d.name.lower() in ("fake", "fake_"):
                fake_dir = d

        if not real_dir or not fake_dir:
            raise FileNotFoundError(f"Could not find real/fake dirs in {raw_path}")

        # Sample and split
        for cls_name, src_dir in [("real", real_dir), ("fake", fake_dir)]:
            images = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.png"))
            random.shuffle(images)
            images = images[:num_samples]
            split_idx = int(len(images) * 0.85)

            for img in images[:split_idx]:
                shutil.copy2(str(img), str(target / "train" / cls_name / img.name))
            for img in images[split_idx:]:
                shutil.copy2(str(img), str(target / "test" / cls_name / img.name))

        logger.info(f"Dataset prepared at: {target}")
        return str(target)

    except ImportError:
        logger.error("kagglehub not installed. Install with: pip install kagglehub")
        sys.exit(1)


def train(args):
    """Train the model."""
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else
                          "cpu")
    logger.info(f"Device: {device}")

    # Dataset
    data_dir = args.data_dir
    if not data_dir:
        logger.info("No --data-dir provided. Downloading Kaggle dataset...")
        data_dir = prepare_kaggle_dataset(str(PROJECT_DIR / "data"), num_samples=args.num_samples)

    train_transform, test_transform = get_transforms()

    train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "train"), transform=train_transform
    )
    test_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "test"), transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2
    )

    logger.info(f"Train: {len(train_dataset)} images, Test: {len(test_dataset)} images")
    logger.info(f"Classes: {train_dataset.classes}")

    # Model
    model = build_model()
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if (batch_idx + 1) % 50 == 0:
                logger.info(
                    f"  Epoch {epoch+1}/{args.epochs} "
                    f"Batch {batch_idx+1}/{len(train_loader)} "
                    f"Loss: {running_loss/(batch_idx+1):.4f} "
                    f"Acc: {100*correct/total:.1f}%"
                )

        train_acc = 100 * correct / total
        scheduler.step()

        # Evaluate
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

        test_acc = 100 * test_correct / test_total
        logger.info(
            f"Epoch {epoch+1}/{args.epochs}: "
            f"Train Acc: {train_acc:.1f}% | "
            f"Test Acc: {test_acc:.1f}%"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            save_path = CHECKPOINTS_DIR / "efficientnet_deepfake.pth"
            CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), str(save_path))
            logger.info(f"  ✓ Best model saved: {save_path} (acc: {test_acc:.1f}%)")

    logger.info(f"\nTraining complete. Best test accuracy: {best_acc:.1f}%")
    logger.info(f"Checkpoint: {CHECKPOINTS_DIR / 'efficientnet_deepfake.pth'}")


def main():
    parser = argparse.ArgumentParser(
        description="Train EfficientNet-B0 Image Deepfake Detector"
    )
    parser.add_argument("--data-dir", type=str, default=None,
                       help="Path to dataset (train/test subdirs with real/fake)")
    parser.add_argument("--num-samples", type=int, default=20000,
                       help="Number of images per class (default: 20000)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
