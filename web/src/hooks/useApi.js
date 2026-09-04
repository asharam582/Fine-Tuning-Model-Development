/**
 * API client for the LoRA Studio FastAPI backend.
 * All requests go through the Vite proxy (/api → localhost:8000).
 */

const BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options.headers },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Request failed: ${res.status}`);
  return data;
}

const api = {
  // System
  systemInfo: () => request('/system/info'),

  // Models
  modelPresets: () => request('/models/presets'),
  modelStatus: () => request('/models/status'),
  loadModel: (model_id) =>
    request('/models/load', {
      method: 'POST',
      body: JSON.stringify({ model_id }),
    }),

  // Datasets
  datasetPresets: () => request('/datasets/presets'),
  datasetStatus: () => request('/datasets/status'),
  loadDataset: (params) =>
    request('/datasets/load', {
      method: 'POST',
      body: JSON.stringify(params),
    }),

  // LoRA
  loraDefaults: () => request('/lora/defaults'),
  loraStatus: () => request('/lora/status'),
  applyLora: (params) =>
    request('/lora/apply', {
      method: 'POST',
      body: JSON.stringify(params),
    }),

  // Training
  trainingDefaults: () => request('/training/defaults'),
  trainingStatus: () => request('/training/status'),
  startTraining: (params) =>
    request('/training/start', {
      method: 'POST',
      body: JSON.stringify(params),
    }),
  trainingHistory: () => request('/training/history'),

  // Generate
  generateDefaults: () => request('/generate/defaults'),
  generate: (params) =>
    request('/generate', {
      method: 'POST',
      body: JSON.stringify(params),
    }),

  // Export
  exportAdapter: (output_name) =>
    request('/export/adapter', {
      method: 'POST',
      body: JSON.stringify({ output_name }),
    }),
  exportMerge: (output_name) =>
    request('/export/merge', {
      method: 'POST',
      body: JSON.stringify({ output_name }),
    }),
};

export default api;
