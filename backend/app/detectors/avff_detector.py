"""
AVFFVideoDetector — Audio-Visual Feature Fusion deepfake detection for video.

Uses the AVFF (Audio-Visual Feature Fusion) architecture matching fusion_best.safetensors:
    1. Extracts visual features from 16 sampled face-crops using CLIP ViT (openai/clip-vit-base-patch16)
    2. Extracts audio features from the audio track using Wav2Vec2 layer-averaged hidden states
    3. Fuses both modality sequences through cross-attention (AVFFNet) and classifies

When the AVFF fusion checkpoint (fusion_best.safetensors) is available, true
audio-visual cross-attention fusion is performed. In addition, independent visual
and audio artifact analyses are performed to supply frame-level and audio XAI evidence.
"""

import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.config import (
    AUDIO_SAMPLE_RATE,
    AVFF_MODEL_CHECKPOINT,
    CHECKPOINTS_DIR,
    DEVICE,
    TEMP_DIR,
    VIDEO_FPS,
    VIDEO_FRAMES_PER_WINDOW,
)
from app.detectors.base_detector import BaseDetector
from app.preprocessing.face import crop_face, detect_faces
from app.preprocessing.video import extract_frames, validate_video

logger = logging.getLogger(__name__)


class AVFFVideoDetector(BaseDetector):
    """
    Audio-Visual video deepfake detector with true feature fusion.

    Uses a multimodal approach:
        - Visual: CLIP ViT-B/16 (768-dim) face-crop feature sequence
        - Audio: Wav2Vec2 layer-averaged (768-dim) acoustic feature sequence
        - Fusion: AVFFNet cross-attention middle fusion
        - Frame-level / Audio-level XAI from dedicated component detectors
    """

    CLASS_NAMES = {0: "real", 1: "fake"}

    def __init__(
        self,
        avff_checkpoint_path: str = AVFF_MODEL_CHECKPOINT,
        device: torch.device = DEVICE,
    ):
        super().__init__(
            name="AVFF Video Deepfake Detector",
            modality="video",
        )
        self.avff_checkpoint_path = avff_checkpoint_path
        self.device = device
        self._image_detector = None
        self._audio_detector = None
        self._avff_model = None
        self._avff_available = False
        self._clip_model = None
        self._w2v_model = None

        # CLIP image normalization constants
        self._clip_mean = torch.tensor(
            (0.4815, 0.4578, 0.4082), device=self.device
        ).view(1, 3, 1, 1)
        self._clip_std = torch.tensor(
            (0.2686, 0.2613, 0.2758), device=self.device
        ).view(1, 3, 1, 1)

    def _load_model(self) -> None:
        """
        Load component models, backbones (CLIP & Wav2Vec2), and the AVFF fusion checkpoint.
        """
        # 1. Load image detector for frame-level analysis and Grad-CAM explanations
        from app.detectors.image_detector import ImageDeepfakeDetector
        self._image_detector = ImageDeepfakeDetector(device=self.device)
        try:
            self._image_detector.ensure_loaded()
            logger.info("Visual detector loaded for video analysis")
        except RuntimeError as e:
            logger.warning(f"Visual detector unavailable: {e}")
            self._image_detector = None

        # 2. Load audio detector for acoustic classification and audio XAI
        from app.detectors.audio_detector import AudioDeepfakeDetector
        self._audio_detector = AudioDeepfakeDetector(device=self.device)
        try:
            self._audio_detector.ensure_loaded()
            logger.info("Audio detector loaded for video analysis")
        except RuntimeError as e:
            logger.warning(f"Audio detector unavailable: {e}")
            self._audio_detector = None

        # 3. Try loading AVFF fusion checkpoint and its feature extractors
        avff_path = Path(self.avff_checkpoint_path)
        if avff_path.exists():
            try:
                logger.info(f"AVFF checkpoint found at {avff_path} — loading fusion network...")
                from app.detectors.avff_model import AVFFNet
                from safetensors.torch import load_file
                from transformers import CLIPVisionModel, Wav2Vec2ForSequenceClassification, Wav2Vec2Model

                # A. Load AVFFNet fusion network
                self._avff_model = AVFFNet().to(self.device)
                state_dict = load_file(str(avff_path))
                self._avff_model.load_state_dict(state_dict, strict=True)
                self._avff_model.eval()

                # B. Load CLIP vision backbone (openai/clip-vit-base-patch16)
                logger.info("Loading CLIP vision backbone for AVFF...")
                self._clip_model = (
                    CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
                    .to(self.device)
                    .eval()
                )

                # C. Load Wav2Vec2 acoustic backbone (facebook/wav2vec2-base)
                logger.info("Loading Wav2Vec2 acoustic backbone (facebook/wav2vec2-base) for AVFF...")
                self._w2v_model = (
                    Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
                    .to(self.device)
                    .eval()
                )

                self._avff_available = True
                logger.info("AVFF fusion model and feature backbones loaded successfully")

            except Exception as e:
                logger.warning(f"AVFF checkpoint found but failed to load: {e}")
                self._avff_available = False
                self._avff_model = None
                self._clip_model = None
                self._w2v_model = None
        else:
            logger.info(
                "AVFF checkpoint not available. Using independent "
                "visual + audio analysis for video deepfake detection."
            )
            self._avff_available = False

        # At least one modality or the fusion model must be available
        if self._image_detector is None and self._audio_detector is None and not self._avff_available:
            raise RuntimeError(
                "Neither visual, audio, nor AVFF detector could be loaded. "
                "Cannot perform video analysis."
            )

    # ── Feature Extraction ───────────────────────────────────────

    def _read_window_frames(
        self,
        video_path: str,
        start_sec: float = 0.0,
        max_sec: float = 6.0,
        n_frames: int = VIDEO_FRAMES_PER_WINDOW,
    ) -> Optional[List[np.ndarray]]:
        """
        Sample n_frames uniformly from [start_sec, start_sec + max_sec].
        Returns list of BGR frame numpy arrays.
        """
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if total <= 0:
            cap.release()
            return None

        first = min(int(start_sec * fps), max(total - 2, 0))
        last = max(min(total, int((start_sec + max_sec) * fps)) - 1, first)
        indices = np.linspace(first, last, n_frames).astype(int)

        frames = []
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                frames.append(f)
            elif frames:
                frames.append(frames[-1])
        cap.release()

        if not frames:
            return None

        while len(frames) < n_frames:
            frames.append(frames[-1])

        return frames

    def _get_face_box(
        self, frames: List[np.ndarray], margin: float = 1.3
    ) -> Tuple[float, float, float]:
        """
        Find primary face bounding box across key frames in the window.
        Returns (cx, cy, s) matching training pipeline in LAV-DF.
        """
        for f in (frames[len(frames) // 2], frames[0], frames[-1]):
            faces = detect_faces(f)
            if faces and len(faces) > 0:
                x, y, w, h = faces[0]
                return x + w / 2.0, y + h / 2.0, max(w, h) * margin
        H, W = frames[0].shape[:2]
        return W / 2.0, H / 2.0, float(min(H, W))

    def _crop_face_square(
        self, frame: np.ndarray, box: Tuple[float, float, float]
    ) -> np.ndarray:
        """Square crop and resize to 224x224 matching training pipeline."""
        cx, cy, s = box
        H, W = frame.shape[:2]
        x0, y0 = int(max(cx - s / 2.0, 0)), int(max(cy - s / 2.0, 0))
        x1, y1 = int(min(cx + s / 2.0, W)), int(min(cy + s / 2.0, H))
        c = frame[y0:y1, x0:x1]
        if c.size == 0:
            c = frame
        return cv2.resize(c, (224, 224), interpolation=cv2.INTER_LINEAR)

    def _extract_visual_features_from_frames(
        self, frames: List[np.ndarray]
    ) -> Optional[torch.Tensor]:
        """
        Extract CLIP ViT visual features from frames using square face crops with 1.3 margin.
        Returns tensor of shape [1, 16, 768] or None.
        """
        if self._clip_model is None or not frames:
            return None

        box = self._get_face_box(frames, margin=1.3)
        crops = [
            cv2.cvtColor(self._crop_face_square(f, box), cv2.COLOR_BGR2RGB)
            for f in frames
        ]

        crops_arr = np.stack(crops)  # [16, 224, 224, 3]
        x = (
            torch.from_numpy(crops_arr)
            .permute(0, 3, 1, 2)
            .float()
            .to(self.device)
            / 255.0
        )
        normed = (x - self._clip_mean) / self._clip_std

        with torch.no_grad():
            v_feats = self._clip_model(pixel_values=normed).pooler_output  # [16, 768]

        return v_feats.unsqueeze(0)  # [1, 16, 768]

    def _extract_audio_features(
        self,
        video_path: str,
        start_sec: float = 0.0,
        max_sec: float = 6.0,
        sr: int = AUDIO_SAMPLE_RATE,
    ) -> Optional[torch.Tensor]:
        """
        Extract Wav2Vec2 layer-averaged audio features directly via ffmpeg stream.
        Returns tensor of shape [1, 50, 768] or None if audio is missing.
        """
        if self._w2v_model is None:
            return None

        try:
            cmd = [
                "ffmpeg", "-v", "error",
                "-ss", str(start_sec),
                "-i", video_path,
                "-t", str(max_sec),
                "-vn", "-ac", "1",
                "-ar", str(sr),
                "-f", "f32le", "-",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=30)
            if not proc.stdout:
                return None

            wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            if wav.size < sr * 0.5:
                return None

            # Normalize per-window
            std = float(wav.std())
            wx = (
                torch.from_numpy((wav - wav.mean()) / (std + 1e-7))[None]
                .float()
                .to(self.device)
            )

            with torch.no_grad():
                hs = self._w2v_model(wx, output_hidden_states=True).hidden_states
                # Mean across all 13 hidden layers, moved to CPU for adaptive pool (MPS does not support non-divisible sizes)
                a_stack = torch.stack(hs, dim=0).mean(dim=0)[0].cpu()  # [T_audio, 768]
                # Adaptive pool temporal dimension to 50 tokens on CPU, then back to device
                a_pooled = F.adaptive_avg_pool1d(a_stack.T[None].float(), 50)[0].T.to(self.device)  # [50, 768]

            return a_pooled.unsqueeze(0)  # [1, 50, 768]

        except Exception as e:
            logger.warning(f"Audio feature extraction failed: {e}")
            return None

    def _detect_leading_silence(
        self, video_path: str, sr: int = AUDIO_SAMPLE_RATE, probe: float = 4.0
    ) -> float:
        """Calculate leading silence duration (capped at 2.0s) matching training pipeline."""
        try:
            cmd = [
                "ffmpeg", "-v", "error",
                "-i", video_path,
                "-t", str(probe),
                "-vn", "-ac", "1",
                "-ar", str(sr),
                "-f", "f32le", "-",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=10)
            if not proc.stdout:
                return 0.0
            w = np.abs(np.frombuffer(proc.stdout, dtype=np.float32))
            if w.size == 0 or w.max() < 1e-6:
                return 0.0
            return float(min(np.argmax(w > 0.02 * w.max()) / sr, 2.0))
        except Exception:
            return 0.0

    # ── Independent Analysis (for frame-by-frame and audio XAI) ──

    def _analyze_visual(
        self, frames_with_timestamps: List[Tuple[np.ndarray, float]],
    ) -> Dict[str, Any]:
        """Analyze video frames for visual deepfake artifacts using image detector."""
        if self._image_detector is None:
            return {"available": False, "reason": "Image detector not loaded"}

        frame_scores = []
        for frame, timestamp in frames_with_timestamps:
            faces = detect_faces(frame)
            face_crop = crop_face(frame, bbox=faces[0]) if faces else None
            if face_crop is None:
                continue

            temp_path = str(TEMP_DIR / f"frame_{timestamp:.2f}.jpg")
            cv2.imwrite(temp_path, face_crop)

            try:
                result = self._image_detector.predict(temp_path)
                frame_scores.append({
                    "timestamp": round(timestamp, 2),
                    "fake_probability": result["probability"],
                    "label": result["label"],
                    "confidence": result["confidence"],
                })
            except Exception as e:
                logger.warning(f"Frame analysis failed at {timestamp:.2f}s: {e}")
            finally:
                Path(temp_path).unlink(missing_ok=True)

        if not frame_scores:
            return {
                "available": True,
                "score": None,
                "frame_scores": [],
                "reason": "No faces detected in video frames",
            }

        fake_probs = [fs["fake_probability"] for fs in frame_scores]
        visual_score = float(np.mean(fake_probs))

        sorted_frames = sorted(
            frame_scores, key=lambda x: x["fake_probability"], reverse=True
        )
        suspicious_frames = sorted_frames[:5]

        return {
            "available": True,
            "score": round(visual_score, 4),
            "frame_scores": frame_scores,
            "suspicious_frames": suspicious_frames,
            "num_frames_analyzed": len(frame_scores),
        }

    def _analyze_audio(self, video_path: str) -> Dict[str, Any]:
        """Analyze video audio track using audio deepfake detector."""
        if self._audio_detector is None:
            return {"available": False, "reason": "Audio detector not loaded"}

        audio_path = None
        try:
            from app.preprocessing.video import extract_audio
            audio_path = extract_audio(video_path)
            result = self._audio_detector.predict(audio_path)

            return {
                "available": True,
                "score": result["probability"],
                "window_scores": result.get("window_scores", []),
                "duration": result.get("duration", 0),
            }
        except Exception as e:
            logger.warning(f"Audio analysis failed: {e}")
            return {
                "available": False,
                "reason": f"Audio analysis failed: {str(e)}",
            }
        finally:
            if audio_path:
                Path(audio_path).unlink(missing_ok=True)

    # ── Prediction ───────────────────────────────────────────────

    def predict(self, file_path: str) -> Dict[str, Any]:
        """
        Run multimodal video analysis.

        Evaluates the video through AVFF cross-attention fusion across temporal
        windows (with multi-window sliding for long videos). Also conducts
        frame-by-frame and acoustic analyses for explainability evidence.
        """
        self.ensure_loaded()

        with self._timer() as timer:
            video_info = validate_video(file_path)
            duration = float(video_info.get("duration", 0.0))

            # Sample frames for frame-by-frame timeline / XAI
            frames_with_ts = extract_frames(file_path, fps=VIDEO_FPS)

            visual_result = self._analyze_visual(frames_with_ts)
            audio_result = self._analyze_audio(file_path)

            fusion_probs = []

            if self._avff_available and self._avff_model is not None:
                # Sliding temporal windows matching training (leading silence trim + 1.5s dense stride)
                ls = self._detect_leading_silence(file_path)
                starts = [0.0]
                if ls > 0.0:
                    starts.append(ls)
                if duration > 6.0:
                    for t in np.arange(1.0, max(duration - 4.0, 1.0), 1.5):
                        starts.append(float(t))
                starts = sorted(list(set(starts)))

                window_avff_scores = []
                for t0 in starts:
                    w_frames = self._read_window_frames(
                        file_path, start_sec=t0, max_sec=6.0, n_frames=VIDEO_FRAMES_PER_WINDOW
                    )
                    if not w_frames:
                        continue

                    v_feats = self._extract_visual_features_from_frames(w_frames)
                    a_feats = self._extract_audio_features(file_path, start_sec=t0, max_sec=6.0)

                    if v_feats is not None:
                        # If audio missing for this window, supply zero-padded acoustic tokens
                        if a_feats is None:
                            a_feats = torch.zeros(1, 50, 768, device=self.device)

                        with torch.no_grad():
                            logit = self._avff_model(v_feats, a_feats)
                            p = float(torch.sigmoid(logit).cpu().item())
                            fusion_probs.append(p)
                            window_avff_scores.append({
                                "timestamp": round(t0, 2),
                                "fake_probability": round(p, 4),
                                "label": "fake" if p >= 0.5 else "real",
                                "confidence": round(p if p >= 0.5 else 1.0 - p, 4),
                            })

            # Determine final AV score
            if fusion_probs:
                max_fusion = float(np.max(fusion_probs))
                mean_fusion = float(np.mean(fusion_probs))
                # If any window detected deepfake manipulation (>= 0.5), prioritize max to catch localized fakes
                raw_fusion_score = max_fusion if max_fusion >= 0.5 else mean_fusion

                # Also inspect if individual modalities found strong signals
                vis_score = visual_result.get("score")
                aud_score = audio_result.get("score")

                # If an individual modality has an overwhelming fake signal (>0.85), incorporate it
                max_single = max([s for s in (vis_score, aud_score) if s is not None] or [0.0])
                if raw_fusion_score < 0.5 and max_single > 0.85:
                    av_score = max_single
                else:
                    av_score = raw_fusion_score

                predicted_label = "fake" if av_score >= 0.5 else "real"
                confidence = av_score if predicted_label == "fake" else (1.0 - av_score)
                analysis_type = "audio-visual-fusion"
                avff_used = True

                # Use window_avff_scores for the temporal timeline
                window_scores = window_avff_scores if window_avff_scores else visual_result.get("frame_scores", [])
                timestamps = [ws.get("timestamp", 0) for ws in window_scores]

            else:
                # Fallback to independent modality scores if AVFF unavailable
                scores = []
                if visual_result.get("available") and visual_result.get("score") is not None:
                    scores.append(visual_result["score"])
                if audio_result.get("available") and audio_result.get("score") is not None:
                    scores.append(audio_result["score"])

                if scores:
                    av_score = float(np.mean(scores))
                    predicted_label = "fake" if av_score >= 0.5 else "real"
                    confidence = av_score if predicted_label == "fake" else (1.0 - av_score)
                else:
                    av_score = 0.5
                    predicted_label = "real"
                    confidence = 0.5

                analysis_type = "independent-multimodal"
                avff_used = False

                # Build timeline window scores from visual frames
                window_scores = visual_result.get("frame_scores", [])
                timestamps = [ws.get("timestamp", 0) for ws in window_scores]

        result = {
            "label": predicted_label,
            "probability": round(av_score, 4),
            "confidence": round(confidence, 4),
            "window_scores": window_scores,
            "timestamps": timestamps,
            "visual_score": visual_result.get("score"),
            "audio_score": audio_result.get("score"),
            "av_score": round(av_score, 4),
            "suspicious_frames": visual_result.get("suspicious_frames", []),
            "model": self.name,
            "processing_time": round(timer.elapsed, 3),
            "video_duration": duration,
            "avff_used": avff_used,
            "modalities_available": {
                "visual": visual_result.get("available", False),
                "audio": audio_result.get("available", False),
                "avff": self._avff_available,
            },
            "analysis_type": analysis_type,
        }

        return result

    def explain(self, file_path: str) -> Dict[str, Any]:
        """Generate video explanation with frame-level and temporal analysis."""
        self.ensure_loaded()

        from app.explainability.video_xai import generate_video_explanation

        prediction = self.predict(file_path)

        explanation = generate_video_explanation(
            video_path=file_path,
            prediction=prediction,
            image_detector=self._image_detector,
            device=self.device,
        )

        return explanation

    def metadata(self) -> Dict[str, Any]:
        base = super().metadata()
        has_checkpoint = Path(self.avff_checkpoint_path).exists()
        base.update({
            "architecture": "AVFF (Audio-Visual Feature Fusion)",
            "avff_checkpoint_available": self._avff_available or has_checkpoint,
            "fusion_model": "AVFFNet (cross-attention, safetensors)" if (self._avff_available or has_checkpoint) else None,
            "visual_detector": (
                self._image_detector.metadata() if self._image_detector else None
            ),
            "audio_detector": (
                self._audio_detector.metadata() if self._audio_detector else None
            ),
            "analysis_type": (
                "audio-visual-fusion" if (self._avff_available or has_checkpoint)
                else "independent-multimodal"
            ),
            "device": str(self.device),
        })
        return base
