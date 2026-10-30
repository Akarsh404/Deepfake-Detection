# 🔬 DeepFake Forensics

**Multimodal Deepfake Detection with Explainable Audio-Visual Forensics**

A research-oriented prototype for detecting AI-generated/manipulated media across images, audio, and video — with explainable AI (XAI) as a core feature.

> B.Tech Major Project — Deepfake Detection System

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    React Frontend (Vite)                     │
│        Upload ─── Processing Status ─── Result Dashboard    │
│       Grad-CAM Viewer │ Spectrogram │ Temporal Graph        │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTP (REST)
┌──────────────────────▼──────────────────────────────────────┐
│                  FastAPI Backend                             │
│                                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐          │
│  │ Image    │  │ Audio    │  │ Video (AVFF)      │          │
│  │ Detector │  │ Detector │  │ Detector          │          │
│  │          │  │          │  │                    │          │
│  │ Efficient│  │ AASIST   │  │ Visual + Audio    │          │
│  │ Net-B0   │  │          │  │ Feature Fusion    │          │
│  └─────┬────┘  └────┬─────┘  └────────┬─────────┘          │
│        │             │                 │                     │
│  ┌─────▼─────────────▼─────────────────▼──────────┐        │
│  │         Explainability (XAI) Layer              │        │
│  │  Grad-CAM │ Spectrogram │ Temporal │ Cross-Modal│        │
│  └─────────────────────────────────────────────────┘        │
│                                                              │
│  ┌──────────────────────────────────────────────────┐       │
│  │         Evidence Fusion Layer                     │       │
│  │    Weighted Average │ Modality Scores Visible     │       │
│  └──────────────────────────────────────────────────┘       │
└──────────────────────────────────────────────────────────────┘
```

## Features

| Modality | Model | XAI Output |
|----------|-------|------------|
| **Image** | EfficientNet-B0 | Grad-CAM heatmap + overlay |
| **Audio** | AASIST (Graph Attention Networks) | Log-mel spectrogram + temporal attribution |
| **Video** | Multimodal (Visual + Audio fusion) | Frame-level Grad-CAM + temporal graph + audio evidence |

- **No fake predictions** — system fails clearly if checkpoints are missing
- **Careful language** — XAI outputs use "model-highlighted regions", not "proof"
- **Modular architecture** — BaseDetector abstraction, plug-and-play detectors
- **Evidence fusion** — transparent weighted average with all modality scores visible

## Quick Start

### 1. Clone & Setup

```bash
cd "deepfake detection system"
```

### 2. Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate          # macOS/Linux
pip install -r requirements.txt

# Download model checkpoints
cd .. && python scripts/download_models.py
```

### 3. Start Backend

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### 5. Open Browser

Navigate to `http://localhost:5173`

## Model Checkpoints

Place checkpoints in `backend/checkpoints/`:

| File | Source | Required For |
|------|--------|-------------|
| `efficientnet_deepfake.pth` | Train via notebook or script | Image detection |
| `AASIST.pth` | [clovaai/aasist](https://github.com/clovaai/aasist) | Audio detection |
| `avff_classifier.pth` | [OpenAVFF](https://github.com/JoeLeelyf/OpenAVFF) (optional) | True A/V fusion |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/analyze/image` | Image deepfake detection |
| POST | `/api/analyze/audio` | Audio deepfake detection |
| POST | `/api/analyze/video` | Video multimodal detection |
| GET | `/api/health` | System health & detector status |

## Testing

```bash
# Smoke test (backend must be running)
python scripts/smoke_test.py --image test.jpg --audio test.wav --video test.mp4

# Health check
curl http://localhost:8000/api/health | python -m json.tool
```

## Project Structure

```
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── config.py            # Configuration
│   │   ├── api/routes.py        # API endpoints
│   │   ├── detectors/           # Model implementations
│   │   ├── explainability/      # XAI modules
│   │   ├── preprocessing/       # Data preprocessing
│   │   ├── fusion/              # Evidence aggregation
│   │   └── schemas/             # Pydantic models
│   ├── checkpoints/             # Model weights (git-ignored)
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main dashboard
│   │   ├── App.css              # Component styles
│   │   ├── index.css            # Design system
│   │   └── services/api.js      # API client
│   └── package.json
├── notebooks/                   # Original notebook (preserved)
├── scripts/                     # Utility scripts
└── README.md
```

## References

- **AASIST**: Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks" (ICASSP 2022)
- **AVFF**: Ilyas et al., "AVFF: Audio-Visual Feature Fusion for Video Deepfake Detection" (CVPR 2024)
- **EfficientNet**: Tan & Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks" (ICML 2019)
- **Grad-CAM**: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization" (ICCV 2017)

## License

For academic use only — B.Tech Major Project.
