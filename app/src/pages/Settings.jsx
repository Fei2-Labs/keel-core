import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { api } from "../api";
import { CheckCircle2, XCircle, RefreshCw, FolderOpen, Save } from "lucide-react";

export default function SettingsPage() {
  const [providers, setProviders] = useState(null);
  const [config, setConfig] = useState(null);
  const [dataDir, setDataDir] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedMessage, setSavedMessage] = useState("");

  async function refresh() {
    setLoading(true);
    try {
      const [p, c] = await Promise.all([api.providers(), api.config()]);
      setProviders(p);
      setConfig(c);
      setDataDir(c.data_dir || "");
    } catch (e) {
      setProviders({ error: e.message });
    }
    setLoading(false);
  }

  useEffect(() => { refresh(); }, []);

  async function pickFolder() {
    try {
      const selected = await open({ directory: true, multiple: false, defaultPath: dataDir });
      if (selected) setDataDir(selected);
    } catch {}
  }

  async function saveDataDir() {
    setSaving(true);
    setSavedMessage("");
    try {
      await api.initConfig({ data_dir: dataDir, copy_example: false });
      setSavedMessage("Saved. Restart the app to load projects from the new folder.");
      await refresh();
    } catch (e) {
      setSavedMessage(`Error: ${e.message}`);
    }
    setSaving(false);
  }

  return (
    <div className="p-6 max-w-3xl mx-auto space-y-6">
      <h1 className="text-xl font-semibold">Settings</h1>

      <section className="bg-surface border border-border rounded-xl p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="font-medium text-sm">Data folder</h2>
          <button onClick={refresh} disabled={loading} className="text-xs text-primary flex items-center gap-1 cursor-pointer hover:underline">
            <RefreshCw size={12} className={loading ? "animate-spin" : ""} /> Refresh
          </button>
        </div>
        <p className="text-xs text-text-muted">Where your projects, notes, decisions, and deliverables are stored.</p>
        <div className="flex gap-2">
          <input
            type="text"
            value={dataDir}
            onChange={(e) => setDataDir(e.target.value)}
            className="flex-1 px-3 py-2 rounded-lg bg-bg border border-border font-mono text-sm"
            placeholder="~/Keel"
          />
          <button onClick={pickFolder} className="px-3 py-2 rounded-lg border border-border bg-bg hover:bg-surface flex items-center gap-2 text-sm cursor-pointer">
            <FolderOpen size={14} /> Browse
          </button>
          <button
            onClick={saveDataDir}
            disabled={saving || !dataDir || dataDir === config?.data_dir}
            className="px-4 py-2 rounded-lg bg-primary text-primary-foreground text-sm font-medium hover:bg-primary/90 disabled:opacity-50 cursor-pointer flex items-center gap-2"
          >
            <Save size={14} /> {saving ? "Saving..." : "Save"}
          </button>
        </div>
        {savedMessage && <p className="text-xs text-text-muted">{savedMessage}</p>}
        {config && (
          <div className="text-xs text-text-muted space-y-1 pt-2 border-t border-border">
            <div>Config file: <code className="font-mono bg-bg px-1 rounded">{config.config_path}</code></div>
            <div>Initialized: {config.initialized ? "yes" : "no"}</div>
          </div>
        )}
      </section>

      <section className="bg-surface border border-border rounded-xl p-5 space-y-4">
        <h2 className="font-medium text-sm">LLM Providers</h2>
        {providers?.error && <p className="text-sm text-danger">{providers.error}</p>}
        {providers?.providers && (
          <div className="space-y-2">
            {providers.providers.map((p, i) => (
              <div key={i} className="flex items-center gap-3 px-3 py-2.5 rounded-lg bg-bg">
                <CheckCircle2 size={16} className="text-success" />
                <span className="text-sm font-medium">{p.name}</span>
                <span className="text-xs text-text-muted ml-auto font-mono">{p.model}</span>
              </div>
            ))}
          </div>
        )}
        <div className="flex items-center gap-3 px-3 py-2.5 rounded-lg bg-bg">
          {providers?.kiro_cli ? (
            <><CheckCircle2 size={16} className="text-success" /><span className="text-sm">Kiro CLI</span><span className="text-xs text-text-muted ml-auto font-mono">{providers.kiro_cli}</span></>
          ) : (
            <><XCircle size={16} className="text-danger" /><span className="text-sm">Kiro CLI not found</span><span className="text-xs text-text-muted ml-auto">Install kiro-cli or set KIRO_BIN</span></>
          )}
        </div>
      </section>

      <section className="bg-surface border border-border rounded-xl p-5 space-y-3">
        <h2 className="font-medium text-sm">Templates</h2>
        <p className="text-xs text-text-muted">Upload PPT/Excel templates via the Artifacts page or drop files into <code className="font-mono bg-bg px-1 rounded">templates/ppt/</code> and <code className="font-mono bg-bg px-1 rounded">templates/xlsx/</code>.</p>
      </section>

      <section className="bg-surface border border-border rounded-xl p-5 space-y-3">
        <h2 className="font-medium text-sm">API Server</h2>
        <p className="text-xs text-text-muted">The backend API runs at <code className="font-mono bg-bg px-1 rounded">http://127.0.0.1:8457</code>. Start it with <code className="font-mono bg-bg px-1 rounded">python3 api/server.py</code>. Every request needs the token in <code className="font-mono bg-bg px-1 rounded">~/.config/keel/api_token</code> (the desktop app reads it for you).</p>
      </section>
    </div>
  );
}
