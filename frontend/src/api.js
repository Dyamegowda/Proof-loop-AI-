const API_BASE = '/api/v1';

let _publisherProjectId = null;

export function setPublisherProjectId(projectId) {
  _publisherProjectId = projectId || null;
}

async function request(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (_publisherProjectId) {
    headers['x-publisher-project-id'] = _publisherProjectId;
  }
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      // ignore json parse error
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  getHealth: () => request('/health'),
  publisherLogin: (payload) =>
    request('/auth/publisher/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getDashboard: () => request('/dashboard'),
  createProject: (name, description = '') =>
    request('/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, description }),
    }),
  getDatasets: () => request('/datasets'),
  inspectDataset: (id, params = {}) => {
    const qs = new URLSearchParams();
    if (params.leakage) qs.set('leakage', 'true');
    if (params.noise_level) qs.set('noise_level', String(params.noise_level));
    if (params.imbalance_ratio) qs.set('imbalance_ratio', String(params.imbalance_ratio));
    const qStr = qs.toString() ? `?${qs.toString()}` : '';
    return request(`/datasets/${encodeURIComponent(id)}/inspect${qStr}`);
  },
  uploadCsv: async (file) => {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${API_BASE}/datasets/upload`, {
      method: 'POST',
      body: form,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Upload failed');
    }
    return res.json();
  },
  parseHypothesis: (query) =>
    request('/hypotheses/parse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    }),
  runExperiment: (payload) =>
    request('/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getExperiments: () => request('/experiments'),
  getExperiment: (id) => request(`/experiments/${encodeURIComponent(id)}`),
  deleteExperiment: (id) =>
    request(`/experiments/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  runBenchmark: (trials_per_scenario = 2) =>
    request('/benchmark/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trials_per_scenario }),
    }),
  getAdaptiveRecommendation: (dataset_id, preferred_metric = null) =>
    request('/adaptive/recommend', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset_id, preferred_metric }),
    }),
  getResearchMemory: (dataset_id) => request(`/memory/${encodeURIComponent(dataset_id)}`),
  getKnowledgeGraph: (dataset_id = null) =>
    request(dataset_id ? `/knowledge-graph?dataset_id=${encodeURIComponent(dataset_id)}` : '/knowledge-graph'),
  replayExperiment: (id) =>
    request(`/experiments/${encodeURIComponent(id)}/replay`, { method: 'POST' }),
  submitDecision: (id, payload) =>
    request(`/experiments/${encodeURIComponent(id)}/decision`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  interveneExperiment: (id, payload) =>
    request(`/experiments/${encodeURIComponent(id)}/intervene`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
