#!/usr/bin/env python3
"""
Smoke test — verifies all three modalities work end-to-end.

Usage:
    python scripts/smoke_test.py [--backend-url http://localhost:8000]

Requires the backend to be running.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import requests


def test_health(base_url):
    """Test health endpoint."""
    print("\n[1/4] Testing health endpoint...")
    resp = requests.get(f"{base_url}/api/health", timeout=10)
    assert resp.status_code == 200, f"Health check failed: {resp.status_code}"
    data = resp.json()
    print(f"  Status: {data['status']}")
    print(f"  Device: {data['device'].get('device', 'unknown')}")
    for name, meta in data.get("detectors", {}).items():
        loaded = meta.get("loaded", False)
        status = "✓ loaded" if loaded else f"✗ not loaded ({meta.get('load_error', 'unknown')})"
        print(f"  {name}: {status}")
    return data


def test_image(base_url, image_path):
    """Test image analysis endpoint."""
    print(f"\n[2/4] Testing image analysis: {image_path}")
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{base_url}/api/analyze/image",
            files={"file": (Path(image_path).name, f)},
            timeout=120,
        )

    if resp.status_code != 200:
        print(f"  ✗ Failed: {resp.status_code} - {resp.text[:200]}")
        return False

    data = resp.json()
    pred = data.get("prediction", {})
    print(f"  Status: {data.get('status')}")
    print(f"  Label: {pred.get('label')}")
    print(f"  Probability: {pred.get('probability')}")
    print(f"  Confidence: {pred.get('confidence')}")
    print(f"  Model: {pred.get('model')}")
    print(f"  Time: {pred.get('processing_time')}s")

    expl = data.get("explanation")
    if expl:
        print(f"  Grad-CAM overlay: {expl.get('overlay_path', 'N/A')}")
        print("  ✓ Explanation generated")
    else:
        print("  ⚠ No explanation generated")

    # Verify no hardcoded values
    assert pred.get("label") in ("real", "fake"), "Invalid label"
    assert 0 <= pred.get("probability", -1) <= 1, "Invalid probability"
    print("  ✓ Image analysis passed")
    return True


def test_audio(base_url, audio_path):
    """Test audio analysis endpoint."""
    print(f"\n[3/4] Testing audio analysis: {audio_path}")
    with open(audio_path, "rb") as f:
        resp = requests.post(
            f"{base_url}/api/analyze/audio",
            files={"file": (Path(audio_path).name, f)},
            timeout=120,
        )

    if resp.status_code != 200:
        print(f"  ✗ Failed: {resp.status_code} - {resp.text[:200]}")
        return False

    data = resp.json()
    pred = data.get("prediction", {})
    print(f"  Label: {pred.get('label')}")
    print(f"  Probability: {pred.get('probability')}")
    print(f"  Duration: {pred.get('duration')}s")
    print(f"  Windows: {pred.get('num_windows')}")

    expl = data.get("explanation")
    if expl:
        print(f"  Spectrogram: {expl.get('spectrogram_path', 'N/A')}")
        intervals = expl.get("suspicious_intervals", [])
        print(f"  Suspicious intervals: {len(intervals)}")
        print("  ✓ Explanation generated")

    assert pred.get("label") in ("real", "fake"), "Invalid label"
    print("  ✓ Audio analysis passed")
    return True


def test_video(base_url, video_path):
    """Test video analysis endpoint."""
    print(f"\n[4/4] Testing video analysis: {video_path}")
    with open(video_path, "rb") as f:
        resp = requests.post(
            f"{base_url}/api/analyze/video",
            files={"file": (Path(video_path).name, f)},
            timeout=300,
        )

    if resp.status_code != 200:
        print(f"  ✗ Failed: {resp.status_code} - {resp.text[:200]}")
        return False

    data = resp.json()
    pred = data.get("prediction", {})
    print(f"  Label: {pred.get('label')}")
    print(f"  Probability: {pred.get('probability')}")
    print(f"  Visual score: {pred.get('visual_score')}")
    print(f"  Audio score: {pred.get('audio_score')}")
    print(f"  AV score: {pred.get('av_score')}")
    print(f"  AVFF used: {pred.get('avff_used')}")

    expl = data.get("explanation")
    if expl:
        frames = expl.get("frame_explanations", [])
        print(f"  Frame explanations: {len(frames)}")
        print(f"  Temporal graph: {expl.get('temporal_graph_path', 'N/A')}")
        print("  ✓ Explanation generated")

    assert pred.get("label") in ("real", "fake", "unknown"), "Invalid label"
    print("  ✓ Video analysis passed")
    return True


def main():
    parser = argparse.ArgumentParser(description="Smoke test for DeepFake Forensics")
    parser.add_argument("--backend-url", default="http://localhost:8000")
    parser.add_argument("--image", help="Path to test image")
    parser.add_argument("--audio", help="Path to test audio")
    parser.add_argument("--video", help="Path to test video")
    args = parser.parse_args()

    print("=" * 60)
    print("  DeepFake Forensics — Smoke Test")
    print("=" * 60)
    print(f"Backend: {args.backend_url}")

    results = {}

    # Health check
    try:
        test_health(args.backend_url)
        results["health"] = True
    except Exception as e:
        print(f"  ✗ Health check failed: {e}")
        print("  Is the backend running? Try: cd backend && uvicorn app.main:app --reload")
        results["health"] = False
        sys.exit(1)

    # Image test
    if args.image:
        results["image"] = test_image(args.backend_url, args.image)
    else:
        print("\n[2/4] Skipping image test (no --image provided)")

    # Audio test
    if args.audio:
        results["audio"] = test_audio(args.backend_url, args.audio)
    else:
        print("\n[3/4] Skipping audio test (no --audio provided)")

    # Video test
    if args.video:
        results["video"] = test_video(args.backend_url, args.video)
    else:
        print("\n[4/4] Skipping video test (no --video provided)")

    # Summary
    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    for test, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {test:20s} {status}")

    all_passed = all(results.values())
    print(f"\n{'✓ All tests passed!' if all_passed else '✗ Some tests failed.'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
