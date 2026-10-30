/**
 * API client for the Deepfake Detection backend.
 */

const API_BASE = '/api';

async function apiRequest(endpoint, options = {}) {
  const response = await fetch(`${API_BASE}${endpoint}`, options);
  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.detail || `API error: ${response.status}`);
  }
  return response.json();
}

export async function analyzeImage(file) {
  const formData = new FormData();
  formData.append('file', file);
  return apiRequest('/analyze/image', { method: 'POST', body: formData });
}

export async function analyzeAudio(file) {
  const formData = new FormData();
  formData.append('file', file);
  return apiRequest('/analyze/audio', { method: 'POST', body: formData });
}

export async function analyzeVideo(file) {
  const formData = new FormData();
  formData.append('file', file);
  return apiRequest('/analyze/video', { method: 'POST', body: formData });
}

export async function healthCheck() {
  return apiRequest('/health');
}
