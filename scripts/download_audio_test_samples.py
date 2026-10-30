#!/usr/bin/env python3
"""
Download audio test samples for demo testing.

Downloads real (bonafide) and fake (spoof) audio from the ASVspoof 2019 LA
dataset — the SAME dataset the AASIST model was trained on.

Also generates simple test videos by combining images + audio.

Usage:
    pip install kagglehub
    python scripts/download_audio_test_samples.py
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

NUM_SAMPLES = 10  # 10 real + 10 fake audio


def find_audio_dirs(raw_path):
    """Find bonafide and spoof audio files from the ASVspoof dataset."""
    raw = Path(raw_path)

    # Look for the protocol file to identify bonafide vs spoof
    protocol_file = None
    for f in raw.rglob("*.txt"):
        if "eval" in f.name.lower() or "dev" in f.name.lower():
            protocol_file = f
            break

    # Find the flac/wav audio directory
    audio_dir = None
    for d in raw.rglob("*"):
        if d.is_dir() and d.name.lower() in ("flac", "wav"):
            audio_dir = d
            break

    # If no specific audio dir, look for audio files directly
    if not audio_dir:
        for d in raw.rglob("*"):
            if d.is_dir():
                flacs = list(d.glob("*.flac"))
                wavs = list(d.glob("*.wav"))
                if len(flacs) + len(wavs) > 10:
                    audio_dir = d
                    break

    return protocol_file, audio_dir


def parse_protocol(protocol_file):
    """Parse ASVspoof protocol file to get bonafide/spoof labels."""
    bonafide_ids = []
    spoof_ids = []

    with open(protocol_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                # Format: SPEAKER_ID AUDIO_ID - ATTACK_TYPE LABEL
                audio_id = parts[1]
                label = parts[-1]  # 'bonafide' or 'spoof'
                if label == "bonafide":
                    bonafide_ids.append(audio_id)
                elif label == "spoof":
                    spoof_ids.append(audio_id)
            elif len(parts) >= 2:
                audio_id = parts[0]
                label = parts[-1]
                if label == "bonafide":
                    bonafide_ids.append(audio_id)
                elif label == "spoof":
                    spoof_ids.append(audio_id)

    return bonafide_ids, spoof_ids


def main():
    print("=" * 60)
    print("Downloading ASVspoof 2019 LA audio test samples...")
    print("=" * 60)

    # Try downloading ASVspoof dataset from Kaggle
    try:
        raw_path = kagglehub.dataset_download("awsaf49/asvspoof-2019-dataset")
        print(f"Downloaded to: {raw_path}")
    except Exception as e1:
        print(f"First dataset not found: {e1}")
        try:
            raw_path = kagglehub.dataset_download("anandsaha/asvspoof-2019-logical-access-dataset")
            print(f"Downloaded to: {raw_path}")
        except Exception as e2:
            print(f"Second dataset not found: {e2}")
            print("\nFalling back to manual instructions...")
            print_manual_instructions()
            return

    raw = Path(raw_path)

    # Explore dataset structure
    print("\nDataset structure:")
    for item in sorted(raw.rglob("*"))[:30]:
        if item.is_dir():
            children = len(list(item.iterdir()))
            print(f"  DIR:  {item.relative_to(raw)} ({children} items)")

    protocol_file, audio_dir = find_audio_dirs(raw_path)

    if protocol_file and audio_dir:
        print(f"\nProtocol: {protocol_file}")
        print(f"Audio dir: {audio_dir}")

        bonafide_ids, spoof_ids = parse_protocol(protocol_file)
        print(f"Found {len(bonafide_ids)} bonafide, {len(spoof_ids)} spoof in protocol")

        # Create output dirs
        real_out = OUTPUT_DIR / "audio_real"
        fake_out = OUTPUT_DIR / "audio_fake"
        real_out.mkdir(parents=True, exist_ok=True)
        fake_out.mkdir(parents=True, exist_ok=True)

        # Copy bonafide samples
        random.shuffle(bonafide_ids)
        copied_real = 0
        for audio_id in bonafide_ids:
            if copied_real >= NUM_SAMPLES:
                break
            # Try .flac and .wav
            for ext in [".flac", ".wav"]:
                src = audio_dir / f"{audio_id}{ext}"
                if src.exists():
                    dest = real_out / f"real_audio_{copied_real + 1}{ext}"
                    shutil.copy2(str(src), str(dest))
                    print(f"  ✓ {dest.name} (bonafide)")
                    copied_real += 1
                    break

        # Copy spoof samples
        random.shuffle(spoof_ids)
        copied_fake = 0
        for audio_id in spoof_ids:
            if copied_fake >= NUM_SAMPLES:
                break
            for ext in [".flac", ".wav"]:
                src = audio_dir / f"{audio_id}{ext}"
                if src.exists():
                    dest = fake_out / f"fake_audio_{copied_fake + 1}{ext}"
                    shutil.copy2(str(src), str(dest))
                    print(f"  ✓ {dest.name} (spoof)")
                    copied_fake += 1
                    break

        print(f"\n{'=' * 60}")
        print(f"Audio samples saved!")
        print(f"  Real: {real_out}/ ({copied_real} files)")
        print(f"  Fake: {fake_out}/ ({copied_fake} files)")
        print(f"{'=' * 60}")

    else:
        # No protocol file — try to find organized dirs
        print("\nNo protocol file found. Looking for organized directories...")
        bonafide_dir = spoof_dir = None

        for d in raw.rglob("*"):
            if d.is_dir():
                name = d.name.lower()
                if name in ("bonafide", "genuine", "real"):
                    bonafide_dir = d
                elif name in ("spoof", "spoofed", "fake"):
                    spoof_dir = d

        if bonafide_dir and spoof_dir:
            copy_from_dirs(bonafide_dir, spoof_dir)
        else:
            # Just grab audio files and split them
            print("Could not find organized dirs. Collecting all audio files...")
            all_audio = []
            for ext in ["*.flac", "*.wav", "*.mp3"]:
                all_audio.extend(list(raw.rglob(ext)))

            if all_audio:
                print(f"Found {len(all_audio)} audio files total")
                random.shuffle(all_audio)

                real_out = OUTPUT_DIR / "audio_real"
                fake_out = OUTPUT_DIR / "audio_fake"
                real_out.mkdir(parents=True, exist_ok=True)
                fake_out.mkdir(parents=True, exist_ok=True)

                # Take first half as "sample set 1", second half as "sample set 2"
                half = min(NUM_SAMPLES, len(all_audio) // 2)
                for i, audio in enumerate(all_audio[:half]):
                    dest = real_out / f"audio_sample_{i+1}{audio.suffix}"
                    shutil.copy2(str(audio), str(dest))
                    print(f"  ✓ {dest.name}")

                print(f"\nSaved {half} audio samples to {real_out}/")
            else:
                print("No audio files found in dataset!")
                print_manual_instructions()


def copy_from_dirs(bonafide_dir, spoof_dir):
    """Copy samples from organized bonafide/spoof directories."""
    real_out = OUTPUT_DIR / "audio_real"
    fake_out = OUTPUT_DIR / "audio_fake"
    real_out.mkdir(parents=True, exist_ok=True)
    fake_out.mkdir(parents=True, exist_ok=True)

    for label, src_dir, out_dir, prefix in [
        ("bonafide", bonafide_dir, real_out, "real_audio"),
        ("spoof", spoof_dir, fake_out, "fake_audio"),
    ]:
        files = []
        for ext in ["*.flac", "*.wav", "*.mp3"]:
            files.extend(list(src_dir.rglob(ext)))
        random.shuffle(files)

        for i, f in enumerate(files[:NUM_SAMPLES]):
            dest = out_dir / f"{prefix}_{i+1}{f.suffix}"
            shutil.copy2(str(f), str(dest))
            print(f"  ✓ {dest.name} ({label})")

    print(f"\nAudio samples saved to {OUTPUT_DIR}/")


def print_manual_instructions():
    """Print manual instructions if automatic download fails."""
    print(f"""
{'=' * 60}
MANUAL AUDIO TEST SAMPLE INSTRUCTIONS
{'=' * 60}

Could not auto-download ASVspoof dataset. Here's what to do:

━━ REAL AUDIO (easy) ━━
  Record 5-10 clips of yourself speaking (10-15 sec each)
  Use your phone's Voice Recorder app
  Save as WAV or MP3
  Put them in: test_samples/audio_real/

━━ FAKE AUDIO (easy) ━━
  Go to https://elevenlabs.io (free tier)
  Generate 5-10 short clips using any AI voice
  Download the MP3 files
  Put them in: test_samples/audio_fake/

━━ REAL VIDEO (easy) ━━
  Record 3-5 selfie videos (5-15 sec each)
  Clear face, good lighting
  Put them in: test_samples/video_real/

━━ FAKE VIDEO ━━
  Search YouTube: "deepfake demo" or "face swap demo"
  Download short clips using https://cobalt.tools
  Put them in: test_samples/video_fake/

{'=' * 60}
""")


if __name__ == "__main__":
    main()
