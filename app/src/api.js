import { invoke } from "@tauri-apps/api/core";

const BASE = "http://127.0.0.1:8457";

// The API needs the per-install bearer token (~/.config/keel/api_token). The desktop app reads it
// through the `api_token` Tauri command; the browser dev UI gets it from VITE_KEEL_API_TOKEN.
let tokenPromise = null;
function apiToken() {
  if (!tokenPromise) {
    const read = window.__TAURI_INTERNALS__
      ? invoke("api_token")
      : Promise.resolve(import.meta.env.VITE_KEEL_API_TOKEN || "");
    tokenPromise = read.then((t) => {
      if (!t) tokenPromise = null; // not there yet (server not started): try again next request
      return t;
    }, (err) => {
      tokenPromise = null;
      throw err;
    });
  }
  return tokenPromise;
}

async function request(path, opts = {}) {
  const token = await apiToken();
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}`, ...opts.headers },
    ...opts,
  });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

export const api = {
  health: () => request("/health"),
  projects: () => request("/projects"),
  project: (slug) => request(`/projects/${slug}`),
  createProject: (data) => request("/projects", { method: "POST", body: JSON.stringify(data) }),
  deleteProject: (slug, removeLocal) => request(`/projects/${slug}?remove_local=${removeLocal}`, { method: "DELETE" }),
  providers: () => request("/providers"),
  chat: (message, project) => request("/chat", { method: "POST", body: JSON.stringify({ message, project }) }),
  search: (query) => request("/memory/search", { method: "POST", body: JSON.stringify({ query }) }),
  ingest: (project, content, title, kind) => request("/ingest", { method: "POST", body: JSON.stringify({ project, content, title, kind }) }),
  logDecision: (data) => request("/tools/log-decision", { method: "POST", body: JSON.stringify(data) }),
  logMeeting: (data) => request("/tools/log-meeting", { method: "POST", body: JSON.stringify(data) }),
  updateTasks: (data) => request("/tools/update-tasks", { method: "POST", body: JSON.stringify(data) }),
  statusReport: (slug) => request(`/tools/status-report/${slug}`, { method: "POST" }),
  raidReview: (data) => request("/tools/raid-review", { method: "POST", body: JSON.stringify(data) }),
  generatePpt: (data) => request("/artifacts/ppt", { method: "POST", body: JSON.stringify(data) }),
  generateExcel: (data) => request("/artifacts/excel", { method: "POST", body: JSON.stringify(data) }),
  generateGantt: (data) => request("/artifacts/gantt", { method: "POST", body: JSON.stringify(data) }),
  generateRisk: (data) => request("/artifacts/risk-matrix", { method: "POST", body: JSON.stringify(data) }),
  templates: (kind) => request(`/templates/${kind}`),
  episodes: (limit) => request(`/memory/episodes?limit=${limit || 50}`),
  config: () => request("/config"),
  initConfig: (data) => request("/config/init", { method: "POST", body: JSON.stringify(data) }),
  skills: () => request("/skills"),
  skill: (name) => request(`/skills/${name}`),
  createSkill: (data) => request("/skills", { method: "POST", body: JSON.stringify(data) }),
  deleteSkill: (name) => request(`/skills/${name}`, { method: "DELETE" }),
  mcpServers: () => request("/mcp/servers"),
};
