"""Local HTTP API — bridges the Keel Python backend to desktop app."""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.memory import (
    PROJECTS, create_project, delete_project, list_projects, search_memory,
    append_episode, read_episodes,
)
from core.llm_client import load_clients_from_env, _find_kiro_cli
from core import config as user_config
from mcp_http import BearerGate
from core.runtime import Runtime
from tools import pm_tools, artifacts
from core.skills import list_skills, load_skill, create_skill, delete_skill

# Where the desktop app (Tauri webview on macOS/Linux/Windows) and the local dev UI (vite) are served from.
DEFAULT_CORS_ORIGINS = [
    "tauri://localhost", "http://tauri.localhost", "https://tauri.localhost",
    "http://localhost:1420", "http://127.0.0.1:1420",
]


def cors_origins() -> list[str]:
    extra = [o.strip() for o in os.environ.get("KEEL_API_CORS_ORIGINS", "").split(",") if o.strip()]
    return DEFAULT_CORS_ORIGINS + extra


class LocalApiAuth:
    """Bearer-token gate in front of every route; the token is read (or created) on the first request."""

    def __init__(self, app):
        self.app = app
        self._gate = None

    async def __call__(self, scope, receive, send):
        if self._gate is None:
            self._gate = BearerGate(self.app, user_config.get_api_token())
        return await self._gate(scope, receive, send)


app = FastAPI(title="Keel API", version="0.1.0")
# Added first = innermost: CORS (preflight, headers on 401s) runs outside the token check.
app.add_middleware(LocalApiAuth)
app.add_middleware(
    CORSMiddleware, allow_origins=cors_origins(), allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

_clients = None
_runtime: Runtime | None = None


def _get_clients():
    global _clients
    if _clients is None:
        _clients = load_clients_from_env()
    return _clients


def _get_runtime() -> Runtime:
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
        threading.Thread(target=_runtime.run_forever, daemon=True).start()
    return _runtime


# ---- Health ----

@app.get("/health")
def health():
    kiro = _find_kiro_cli()
    return {
        "status": "ok",
        "kiro_cli": kiro or "not found",
        "providers": [c.backend.__class__.__name__ for c in _get_clients()],
    }


# ---- Config / first-run wizard ----

class ConfigInit(BaseModel):
    data_dir: str
    copy_example: bool = True


@app.get("/config")
def get_config():
    cfg = user_config.load_config()
    return {
        "initialized": user_config.is_initialized(),
        "data_dir": str(user_config.get_data_dir()),
        "config_path": str(user_config.CONFIG_PATH),
        "default_data_dir": str(user_config.DEFAULT_DATA_DIR),
        "raw": cfg,
    }


@app.post("/config/init")
def post_config_init(body: ConfigInit):
    cfg = user_config.initialize(body.data_dir, copy_example=body.copy_example)
    return {"status": "ok", "config": cfg, "restart_required": True}


# ---- Projects ----

class ProjectCreate(BaseModel):
    slug: str
    title: str
    one_liner: str = ""
    source_path: str = ""


@app.get("/projects")
def get_projects():
    return {"projects": list_projects()}


@app.post("/projects")
def create_project_endpoint(body: ProjectCreate):
    try:
        p = create_project(body.slug, body.title, body.one_liner, body.source_path)
        return {"status": "created", "path": str(p)}
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.get("/projects/{slug}")
def get_project(slug: str):
    p = PROJECTS / slug
    if not p.exists():
        raise HTTPException(404, f"Project {slug} not found")
    files = {}
    for f in ("brief.md", "tasks.md", "decisions.md", "raid.md", "stakeholders.md", "plan.md"):
        fp = p / f
        if fp.exists():
            files[f] = fp.read_text(encoding="utf-8")
    meetings = []
    md = p / "meetings"
    if md.exists():
        meetings = sorted([m.name for m in md.glob("*.md")], reverse=True)
    deliverables = []
    dd = p / "deliverables"
    if dd.exists():
        deliverables = sorted([d.name for d in dd.iterdir() if d.is_file()], reverse=True)
    return {"slug": slug, "files": files, "meetings": meetings, "deliverables": deliverables}


@app.delete("/projects/{slug}")
def delete_project_endpoint(slug: str, remove_local: bool = False):
    try:
        delete_project(slug, remove_local=remove_local)
        return {"status": "deleted", "slug": slug, "removed_local": remove_local}
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


# ---- PM Tools ----

class DecisionBody(BaseModel):
    project: str
    title: str
    decision: str
    status: str = "Accepted"
    context: str = ""
    consequences: str = ""
    owner: str = ""


@app.post("/tools/log-decision")
def api_log_decision(body: DecisionBody):
    r = pm_tools.log_decision(body.model_dump(), anchor="")
    return r.data


class MeetingBody(BaseModel):
    project: str | None = None
    title: str
    date: str = ""
    attendees: list[str] = []
    notes: str = ""
    decisions: str = ""
    actions: str = ""
    questions: str = ""


@app.post("/tools/log-meeting")
def api_log_meeting(body: MeetingBody):
    r = pm_tools.log_meeting(body.model_dump(), anchor="")
    return r.data


class TaskBody(BaseModel):
    project: str
    op: str = "add"
    id: str = ""
    title: str = ""
    status: str = ""
    owner: str = ""
    due: str = ""


@app.post("/tools/update-tasks")
def api_update_tasks(body: TaskBody):
    r = pm_tools.update_tasks(body.model_dump(), anchor="")
    return r.data


@app.post("/tools/status-report/{slug}")
def api_status_report(slug: str):
    r = pm_tools.status_report({"project": slug}, anchor="")
    return r.data


@app.post("/tools/raid-review")
def api_raid_review(body: dict):
    r = pm_tools.raid_review(body, anchor="")
    return r.data if isinstance(r.data, dict) else {"content": r.data}


# ---- Artifacts ----

class PptBody(BaseModel):
    project: str
    title: str = ""
    template: str = ""
    slides: list[dict] = []


@app.post("/artifacts/ppt")
def api_generate_ppt(body: PptBody):
    r = artifacts.generate_ppt(body.model_dump(), anchor="")
    return r.data


class ExcelBody(BaseModel):
    project: str
    title: str = ""
    template: str = ""
    headers: list[str] = []
    rows: list = []


@app.post("/artifacts/excel")
def api_generate_excel(body: ExcelBody):
    r = artifacts.generate_excel(body.model_dump(), anchor="")
    return r.data


class GanttBody(BaseModel):
    project: str
    tasks: list[dict]


@app.post("/artifacts/gantt")
def api_generate_gantt(body: GanttBody):
    r = artifacts.generate_gantt(body.model_dump(), anchor="")
    return r.data


class RiskBody(BaseModel):
    project: str
    risks: list[dict] = []


@app.post("/artifacts/risk-matrix")
def api_generate_risk_matrix(body: RiskBody):
    r = artifacts.generate_risk_matrix(body.model_dump(), anchor="")
    return r.data


# ---- Memory / Search ----

class SearchBody(BaseModel):
    query: str
    max_hits: int = 20


@app.post("/memory/search")
def api_search(body: SearchBody):
    return {"results": search_memory(body.query, max_hits=body.max_hits)}


@app.get("/memory/episodes")
def api_episodes(limit: int = 50, project: str | None = None):
    return {"episodes": read_episodes(limit=limit, project=project)}


# ---- Ingest ----

class IngestBody(BaseModel):
    project: str
    content: str
    title: str = ""
    kind: str = "note"


@app.post("/ingest")
def api_ingest(body: IngestBody):
    p = PROJECTS / body.project
    if not p.exists():
        raise HTTPException(404, f"Project {body.project} not found")
    from datetime import datetime
    import re
    title = body.title or "untitled"
    fname = f"{datetime.now():%Y-%m-%d}_{re.sub(r'[^a-z0-9-]+', '-', title.lower()).strip('-')}.md"
    dest = p / "notes"
    dest.mkdir(exist_ok=True)
    (dest / fname).write_text(body.content, encoding="utf-8")
    append_episode(f"Ingested {body.kind}: {title}", kind="ingest", project=body.project)
    return {"status": "success", "path": str(dest / fname)}


@app.post("/ingest/file")
async def api_ingest_file(project: str, file: UploadFile = File(...)):
    p = PROJECTS / project
    if not p.exists():
        raise HTTPException(404, f"Project {project} not found")
    dest = p / "notes"
    dest.mkdir(exist_ok=True)
    content = await file.read()
    (dest / file.filename).write_bytes(content)
    append_episode(f"Ingested file: {file.filename}", kind="ingest", project=project)
    return {"status": "success", "path": str(dest / file.filename)}


# ---- Chat (agentic) ----

class ChatBody(BaseModel):
    message: str
    project: str | None = None


@app.post("/chat")
def api_chat(body: ChatBody):
    runtime = _get_runtime()
    query = body.message
    if body.project and not query.lstrip().startswith("/"):  # keep slash commands (e.g. /approve <id>) intact
        query = f"[Active project: {body.project}] {query}"
    output_queue = runtime.put_task(query, source="api")
    # Collect the full agent response
    result = ""
    while True:
        try:
            item = output_queue.get(timeout=120)
        except Exception:
            raise HTTPException(504, "Agent timed out")
        if "done" in item:
            result = item["done"]
            break
    return {"response": result}


# ---- Skills ----

@app.get("/skills")
def api_list_skills():
    return {"skills": list_skills()}


@app.get("/skills/{name}")
def api_get_skill(name: str):
    skill = load_skill(name)
    if not skill:
        raise HTTPException(404, f"Skill '{name}' not found")
    return skill


class SkillCreate(BaseModel):
    name: str
    content: str
    tools: list[dict] = []


@app.post("/skills")
def api_create_skill(body: SkillCreate):
    path = create_skill(body.name, body.content, body.tools or None)
    return {"status": "created", "path": str(path)}


@app.delete("/skills/{name}")
def api_delete_skill(name: str):
    ok = delete_skill(name)
    if not ok:
        raise HTTPException(404, f"Skill '{name}' not found")
    return {"status": "deleted"}


# ---- MCP ----

@app.get("/mcp/servers")
def api_mcp_servers():
    runtime = _get_runtime()
    return {"servers": runtime.mcp_manager.list_servers()}


# ---- Templates ----

@app.post("/templates/{kind}")
async def upload_template(kind: str, file: UploadFile = File(...)):
    if kind not in ("ppt", "xlsx"):
        raise HTTPException(400, f"Invalid template kind: {kind}")
    dest = ROOT / "templates" / kind
    dest.mkdir(parents=True, exist_ok=True)
    content = await file.read()
    (dest / file.filename).write_bytes(content)
    return {"status": "uploaded", "path": str(dest / file.filename)}


@app.get("/templates/{kind}")
def list_templates(kind: str):
    if kind not in ("ppt", "xlsx"):
        raise HTTPException(400, f"Invalid template kind: {kind}")
    d = ROOT / "templates" / kind
    if not d.exists():
        return {"templates": []}
    return {"templates": [f.name for f in d.iterdir() if f.is_file()]}


# ---- Providers ----

@app.get("/providers")
def get_providers():
    clients = _get_clients()
    return {
        "providers": [
            {"name": c.backend.__class__.__name__, "model": getattr(c.backend, "model", "unknown")}
            for c in clients
        ],
        "kiro_cli": _find_kiro_cli(),
    }


def start(host: str = "127.0.0.1", port: int = 8457):
    import uvicorn
    print(f"Keel API token: {user_config.API_TOKEN_PATH} (send it as 'Authorization: Bearer <token>')")
    user_config.get_api_token()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start()
