import { useState, useRef, useCallback } from 'react';
import { analyzeImage, analyzeAudio, analyzeVideo } from './services/api';
import './App.css';

/* ── SVG Icons ──────────────────────────────────────────────── */
function BrandLogo() {
  return (
    <div className="brand-icon-wrapper" aria-hidden="true">
      <svg width="56" height="56" viewBox="0 0 56 56" fill="none" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <radialGradient id="tsLensGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#ffffff" stopOpacity="1" />
            <stop offset="45%" stopColor="#e2e8f0" stopOpacity="0.9" />
            <stop offset="100%" stopColor="#94a3b8" stopOpacity="0.3" />
          </radialGradient>
          <filter id="tsGlowFilter" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur in="SourceGraphic" stdDeviation="3.5" />
          </filter>
        </defs>
        {/* Reticle corner brackets */}
        <path d="M 13 21 V 15 C 13 13.34 14.34 12 16 12 H 22" stroke="#e2e8f0" strokeWidth="2.8" strokeLinecap="round" />
        <path d="M 34 12 H 40 C 41.66 12 43 13.34 43 15 V 21" stroke="#e2e8f0" strokeWidth="2.8" strokeLinecap="round" />
        <path d="M 13 35 V 41 C 13 42.66 14.34 44 16 44 H 22" stroke="#e2e8f0" strokeWidth="2.8" strokeLinecap="round" />
        <path d="M 34 44 H 40 C 41.66 44 43 42.66 43 41 V 35" stroke="#e2e8f0" strokeWidth="2.8" strokeLinecap="round" />
        {/* Glowing lens/core */}
        <circle cx="28" cy="28" r="10" fill="#93c5fd" opacity="0.3" filter="url(#tsGlowFilter)" />
        <circle cx="28" cy="28" r="7.5" fill="url(#tsLensGlow)" />
        <circle cx="28" cy="28" r="7.5" stroke="#ffffff" strokeWidth="0.8" opacity="0.9" />
      </svg>
    </div>
  );
}

function ImageIcon({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="3" y="3" width="18" height="18" rx="4" />
      <circle cx="8.5" cy="8.5" r="1.5" />
      <path d="M21 15l-5-5L5 21" />
    </svg>
  );
}

function AudioIcon({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <line x1="3" y1="12" x2="5" y2="12" />
      <line x1="8" y1="8" x2="8" y2="16" />
      <line x1="12" y1="4" x2="12" y2="20" />
      <line x1="16" y1="8" x2="16" y2="16" />
      <line x1="19" y1="12" x2="21" y2="12" />
    </svg>
  );
}

function VideoIcon({ size = 18 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="2" y="5" width="14" height="14" rx="3" />
      <polygon points="22 8 16 12 22 16 22 8" />
    </svg>
  );
}

const TABS = [
  { id: 'image', label: 'Image', icon: <ImageIcon size={17} />, accept: '.jpg,.jpeg,.png,.webp,.bmp' },
  { id: 'audio', label: 'Audio', icon: <AudioIcon size={17} />, accept: '.wav,.mp3,.m4a,.ogg,.flac' },
  { id: 'video', label: 'Video', icon: <VideoIcon size={17} />, accept: '.mp4,.avi,.mov,.mkv,.webm' },
];

const STEPS = {
  image: ['Validating file...', 'Preprocessing image...', 'Running detector...', 'Generating Grad-CAM...'],
  audio: ['Validating file...', 'Extracting audio...', 'Analyzing windows...', 'Generating spectrogram...'],
  video: ['Validating file...', 'Extracting frames...', 'Analyzing audio...', 'Running detector...', 'Generating explanations...'],
};

function VerdictBadge({ label }) {
  const isFake = label === 'fake';
  return (
    <div className={`verdict-badge ${isFake ? 'fake' : 'real'}`}>
      <span className="verdict-icon">{isFake ? '⚠' : '✓'}</span>
      {label.toUpperCase()}
    </div>
  );
}

function ConfidenceBar({ probability, label }) {
  const isFake = label === 'fake';
  const pct = Math.round((probability ?? 0) * 100);
  return (
    <div className="confidence-section">
      <div className="confidence-label">
        <span>Fake Probability</span>
        <span>{pct}%</span>
      </div>
      <div className="confidence-bar">
        <div
          className={`confidence-fill ${isFake ? 'fake' : 'real'}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function Metadata({ items }) {
  return (
    <div className="metadata-section">
      {items.map(({ label, value }) => (
        <div key={label} className="metadata-item">
          <div className="meta-label">{label}</div>
          <div className="meta-value">{value}</div>
        </div>
      ))}
    </div>
  );
}

function ImageResult({ data }) {
  const { prediction, explanation } = data;
  return (
    <div className={`result-card verdict-${prediction.label}`}>
      <div className="result-header">
        <div>
          <div className="result-title">Image Analysis Result</div>
          <VerdictBadge label={prediction.label} />
        </div>
        <ConfidenceBar probability={prediction.probability} label={prediction.label} />
      </div>

      {explanation && (
        <div className="evidence-section">
          <h3>🔍 Visual Evidence</h3>
          <div className="evidence-grid">
            <div className="evidence-image">
              <img src={explanation.original_path} alt="Original" />
              <div className="evidence-caption">Original Image</div>
            </div>
            <div className="evidence-image">
              <img src={explanation.overlay_path} alt="Grad-CAM Overlay" />
              <div className="evidence-caption">Grad-CAM Overlay</div>
            </div>
            <div className="evidence-image">
              <img src={explanation.heatmap_path} alt="Heatmap" />
              <div className="evidence-caption">Attention Heatmap</div>
            </div>
          </div>
          {explanation.description && (
            <div className="description-box">{explanation.description}</div>
          )}
        </div>
      )}

      <Metadata items={[
        { label: 'Model', value: prediction.model },
        { label: 'Processing Time', value: `${prediction.processing_time}s` },
        { label: 'Confidence', value: `${Math.round(prediction.confidence * 100)}%` },
      ]} />
    </div>
  );
}

function AudioResult({ data }) {
  const { prediction, explanation } = data;
  return (
    <div className={`result-card verdict-${prediction.label}`}>
      <div className="result-header">
        <div>
          <div className="result-title">Audio Analysis Result</div>
          <VerdictBadge label={prediction.label} />
        </div>
        <ConfidenceBar probability={prediction.probability} label={prediction.label} />
      </div>

      {explanation && (
        <>
          {explanation.attribution_path && (
            <div className="visualization-section">
              <h3>📊 Spectrogram & Attribution</h3>
              <img src={explanation.attribution_path} alt="Audio Attribution" />
            </div>
          )}

          {explanation.suspicious_intervals?.length > 0 && (
            <div className="evidence-section" style={{ marginTop: '16px' }}>
              <h3>⏱️ Suspicious Intervals</h3>
              <ul className="intervals-list">
                {explanation.suspicious_intervals.map((si, i) => (
                  <li key={i} className="interval-tag">
                    {si.start_time.toFixed(1)}s – {si.end_time.toFixed(1)}s
                  </li>
                ))}
              </ul>
            </div>
          )}

          {explanation.description && (
            <div className="description-box">{explanation.description}</div>
          )}
        </>
      )}

      <Metadata items={[
        { label: 'Model', value: prediction.model },
        { label: 'Duration', value: `${prediction.duration}s` },
        { label: 'Windows Analyzed', value: String(prediction.num_windows ?? '-') },
        { label: 'Processing Time', value: `${prediction.processing_time}s` },
      ]} />
    </div>
  );
}

function VideoResult({ data }) {
  const { prediction, explanation } = data;
  return (
    <div className={`result-card verdict-${prediction.label}`}>
      <div className="result-header">
        <div>
          <div className="result-title">Video Analysis Result</div>
          <VerdictBadge label={prediction.label} />
        </div>
        <ConfidenceBar probability={prediction.probability} label={prediction.label} />
      </div>

      {/* Score breakdown */}
      <div className="evidence-section">
        <h3>📈 Modality Scores</h3>
        <div className="metadata-section" style={{ borderTop: 'none', paddingTop: 0 }}>
          {prediction.visual_score != null && (
            <div className="metadata-item">
              <div className="meta-label">Visual Score</div>
              <div className="meta-value">{Math.round(prediction.visual_score * 100)}%</div>
            </div>
          )}
          {prediction.audio_score != null && (
            <div className="metadata-item">
              <div className="meta-label">Audio Score</div>
              <div className="meta-value">{Math.round(prediction.audio_score * 100)}%</div>
            </div>
          )}
          {prediction.av_score != null && (
            <div className="metadata-item">
              <div className="meta-label">Combined A/V Score</div>
              <div className="meta-value">{Math.round(prediction.av_score * 100)}%</div>
            </div>
          )}
        </div>
      </div>

      {/* Temporal graph */}
      {explanation?.temporal_graph_path && (
        <div className="visualization-section">
          <h3>📉 Temporal Analysis</h3>
          <img src={explanation.temporal_graph_path} alt="Temporal Probability" />
        </div>
      )}

      {/* Frame-level evidence */}
      {explanation?.frame_explanations?.length > 0 && (
        <div className="evidence-section">
          <h3>🖼️ Suspicious Frames</h3>
          <div className="evidence-grid">
            {explanation.frame_explanations.map((fe, i) => (
              <div key={i} className="evidence-image">
                <img src={fe.overlay_path} alt={`Frame at ${fe.timestamp}s`} />
                <div className="evidence-caption">
                  {fe.timestamp.toFixed(1)}s — {Math.round(fe.fake_probability * 100)}% fake prob.
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Audio evidence */}
      {explanation?.audio_explanation?.attribution_path && (
        <div className="visualization-section">
          <h3>🎵 Audio Evidence</h3>
          <img src={explanation.audio_explanation.attribution_path} alt="Audio Analysis" />
        </div>
      )}

      {explanation?.description && (
        <div className="description-box">{explanation.description}</div>
      )}

      <Metadata items={[
        { label: 'Model', value: prediction.model },
        { label: 'Analysis Type', value: prediction.analysis_type || '-' },
        { label: 'Video Duration', value: `${prediction.video_duration}s` },
        { label: 'Processing Time', value: `${prediction.processing_time}s` },
        { label: 'AVFF Used', value: prediction.avff_used ? 'Yes' : 'No (independent)' },
      ]} />
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState('image');
  const [dragOver, setDragOver] = useState(false);
  const [processing, setProcessing] = useState(false);
  const [currentStep, setCurrentStep] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const handleFile = useCallback(async (file) => {
    setResult(null);
    setError(null);
    setProcessing(true);
    setCurrentStep(0);

    // Simulate step progression
    const steps = STEPS[activeTab];
    const stepInterval = setInterval(() => {
      setCurrentStep(prev => Math.min(prev + 1, steps.length - 1));
    }, 1500);

    try {
      let data;
      if (activeTab === 'image') data = await analyzeImage(file);
      else if (activeTab === 'audio') data = await analyzeAudio(file);
      else data = await analyzeVideo(file);

      setResult({ type: activeTab, data });
    } catch (err) {
      setError(err.message || 'Analysis failed');
    } finally {
      clearInterval(stepInterval);
      setProcessing(false);
    }
  }, [activeTab]);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const onFileSelect = useCallback((e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  }, [handleFile]);

  return (
    <>
      <header className="app-header">
        <div className="brand-container">
          <BrandLogo />
          <h1>TrueSight</h1>
          <p>Multimodal and Explainable Deepfake Detection</p>
        </div>
      </header>

      <main className="app-main">
        {/* Upload tabs */}
        <div className="upload-section">
          <div className="upload-tabs">
            {TABS.map(tab => (
              <button
                key={tab.id}
                className={`upload-tab ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => { setActiveTab(tab.id); setResult(null); setError(null); }}
                disabled={processing}
              >
                <span className="tab-svg-icon">{tab.icon}</span>
                <span>{tab.label}</span>
              </button>
            ))}
          </div>

          {/* Drop zone */}
          {!processing && !result && (
            <div
              className={`drop-zone ${dragOver ? 'drag-over' : ''}`}
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={onDrop}
              onClick={() => fileInputRef.current?.click()}
            >
              <div className="drop-icon">
                {activeTab === 'image' && <ImageIcon size={54} />}
                {activeTab === 'audio' && <AudioIcon size={54} />}
                {activeTab === 'video' && <VideoIcon size={54} />}
              </div>
              <div className="drop-text">
                Drop your {activeTab} file here or click to browse
              </div>
              <div className="drop-subtext">
                Supported: {TABS.find(t => t.id === activeTab)?.accept}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept={TABS.find(t => t.id === activeTab)?.accept}
                onChange={onFileSelect}
              />
            </div>
          )}

          {/* Processing status */}
          {processing && (
            <div className="processing-status">
              <div className="processing-spinner" />
              <ul className="processing-steps">
                {STEPS[activeTab].map((step, i) => (
                  <li
                    key={i}
                    className={`processing-step ${i === currentStep ? 'active' : ''} ${i < currentStep ? 'done' : ''}`}
                  >
                    <span>{i < currentStep ? '✓' : i === currentStep ? '⟳' : '○'}</span>
                    <span>{step}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Error */}
        {error && (
          <div className="error-message">
            <div>⚠ {error}</div>
            <button
              style={{ marginTop: 12, background: 'none', border: '1px solid currentColor', color: 'inherit', padding: '6px 14px', borderRadius: 8, cursor: 'pointer', fontFamily: 'inherit' }}
              onClick={() => { setError(null); setResult(null); }}
            >
              Try Again
            </button>
          </div>
        )}

        {/* Results */}
        {result && (
          <>
            {result.type === 'image' && <ImageResult data={result.data} />}
            {result.type === 'audio' && <AudioResult data={result.data} />}
            {result.type === 'video' && <VideoResult data={result.data} />}
            <div style={{ textAlign: 'center', marginTop: 8 }}>
              <button
                className="btn-primary-action"
                onClick={() => { setResult(null); setError(null); }}
              >
                Analyze Another File
              </button>
            </div>
          </>
        )}
      </main>

      <footer className="app-footer">
        TrueSight • Multimodal Deepfake Detection with Explainable Audio-Visual Forensic 
      </footer>
    </>
  );
}
