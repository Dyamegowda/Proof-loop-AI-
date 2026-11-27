const API_BASE = '/api/v1';
const STORAGE_PUB_KEY = 'proofloop_publisher_session';

function readStoredSession() {
  try {
    const raw = localStorage.getItem(STORAGE_PUB_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

let _publisherProjectId = readStoredSession()?.default_project_id || null;
let _publisherUserId = readStoredSession()?.user_id || null;

export function setPublisherProjectId(projectId) {
  _publisherProjectId = projectId || null;
}

export function setPublisherSession(session) {
  _publisherProjectId = session?.default_project_id || null;
  _publisherUserId = session?.user_id || null;
}

function buildAuthHeaders(extra = {}) {
  const headers = { ...extra };
  const stored = !_publisherProjectId || !_publisherUserId ? readStoredSession() : null;
  const projId = _publisherProjectId || stored?.default_project_id || null;
  const userId = _publisherUserId || stored?.user_id || null;
  if (projId) {
    headers['x-publisher-project-id'] = String(projId);
  }
  if (userId) {
    headers['x-publisher-user-id'] = String(userId);
  }
  return headers;
}

async function request(path, options = {}) {
  const headers = buildAuthHeaders(options.headers || {});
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
  getAuthConfig: () => request('/auth/config'),
  googleLogin: (payload) =>
    request('/auth/google', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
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
      headers: buildAuthHeaders(),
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
