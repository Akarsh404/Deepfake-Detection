"""
Quick test script to verify the Wav2Vec2 audio deepfake detection model loads
and runs inference on the test samples.

Usage:
    cd backend
    source venv/bin/activate
    python -m scripts.test_audio_model
    
    OR from project root:
    python backend/scripts/test_audio_model.py
"""

import sys
import os

# Add backend to path so we can import app modules
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, backend_dir)


def main():
    print("=" * 60)
    print("  Wav2Vec2 Audio Deepfake Detection — Model Test")
    print("=" * 60)

    # ── Step 1: Check model files exist ──
    from app.config import AUDIO_MODEL_DIR, CHECKPOINTS_DIR
    from pathlib import Path

    model_path = Path(AUDIO_MODEL_DIR)
    print(f"\n[1/4] Checking model directory: {model_path}")
    
    required_files = ["config.json", "model.safetensors", "detector_meta.json"]
    for f in required_files:
        fp = model_path / f
        status = "✅" if fp.exists() else "❌ MISSING"
        size = f" ({fp.stat().st_size / 1e6:.1f} MB)" if fp.exists() else ""
        print(f"      {status} {f}{size}")

    if not (model_path / "config.json").exists():
        print("\n❌ Model files not found. Cannot proceed.")
        sys.exit(1)

    # ── Step 2: Load the detector ──
    print(f"\n[2/4] Loading Wav2Vec2 audio detector...")
    from app.detectors.audio_detector import AudioDeepfakeDetector
    
    detector = AudioDeepfakeDetector()
    detector.ensure_loaded()
    print(f"      ✅ Model loaded on device: {detector.device}")
    print(f"      Class names: {detector.CLASS_NAMES}")

    # ── Step 3: Run on test samples ──
    test_dirs = {
        "fake": Path(backend_dir).parent / "test_samples" / "audio_fake",
        "real": Path(backend_dir).parent / "test_samples" / "audio_real",
    }

    print(f"\n[3/4] Running inference on test samples...")
    results = []

    for expected_label, test_dir in test_dirs.items():
        if not test_dir.exists():
            print(f"      ⚠️  {test_dir} not found, skipping")
            continue
        
        audio_files = sorted(test_dir.glob("*"))
        audio_files = [
            f for f in audio_files 
            if f.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
        ]
        
        if not audio_files:
            print(f"      ⚠️  No audio files in {test_dir}")
            continue

        for audio_file in audio_files:
            try:
                result = detector.predict(str(audio_file))
                correct = result["label"] == expected_label
                icon = "✅" if correct else "⚠️"
                results.append({
                    "file": audio_file.name,
                    "expected": expected_label,
                    "predicted": result["label"],
                    "probability": result["probability"],
                    "confidence": result["confidence"],
                    "correct": correct,
                    "windows": result["num_windows"],
                    "time": result["processing_time"],
                })
                print(
                    f"      {icon} {audio_file.name:30s} "
                    f"expected={expected_label:4s}  "
                    f"predicted={result['label']:4s}  "
                    f"fake_prob={result['probability']:.4f}  "
                    f"conf={result['confidence']:.4f}  "
                    f"windows={result['num_windows']}  "
                    f"time={result['processing_time']:.2f}s"
                )
            except Exception as e:
                print(f"      ❌ {audio_file.name}: {e}")

    # ── Step 4: Summary ──
    print(f"\n[4/4] Summary")
    print("-" * 40)
    if results:
        correct = sum(1 for r in results if r["correct"])
        total = len(results)
        print(f"      Accuracy: {correct}/{total} ({correct/total*100:.1f}%)")
        avg_time = sum(r["time"] for r in results) / total
        print(f"      Avg inference time: {avg_time:.2f}s")
    else:
        print("      No test samples found. Add audio files to:")
        print(f"        test_samples/audio_fake/  (fake audio)")
        print(f"        test_samples/audio_real/  (real audio)")

    # ── Model metadata ──
    meta = detector.metadata()
    print(f"\n  Model Info:")
    print(f"      Architecture: {meta['architecture']}")
    print(f"      Base model:   {meta['base_model']}")
    print(f"      Device:       {meta['device']}")
    print(f"      Normalization: {meta['normalization']}")

    print("\n" + "=" * 60)
    print("  Test complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
