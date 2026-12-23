"""`fei2_agent_core.MemoryStore` over Keel's file memory (L0–L4 and the wiki).

Nothing on disk changes shape. Reads see what is already there:

- global scope (`WORKSPACE` / "global"): the files under L0_meta, L1_insight, L2_facts, L3_sops
  and wiki/ (repo reference memory and the user's), plus episodes that name no project;
- project scope (`PROJECT` / <slug>): episodes tagged with that project, plus the text files under
  `projects/<slug>/`.

Layer and project files are read-only records (id `file:<data|repo>:<path>`, newest-modified first). `put`
never edits them: it appends one line to the L4 episode log (`memory/episodes/sessions.jsonl`),
shaped like Keel's own episodes (`summary` holds the content, so `search_memory` and
`read_episodes` see it) with the record's scope, provenance, visibility and idempotency key under
a `record` key. Scopes other than global/project (role, agent, other workspaces) are stored the
same way and only ever recalled by an explicit request for them.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import AbstractSet, Sequence

from fei2_agent_core import MemoryRecord, MemoryScope, Provenance, ScopeKind, Visibility

GLOBAL_SCOPE = MemoryScope(kind=ScopeKind.WORKSPACE, key="global")
GLOBAL_LAYERS = ("L0_meta", "L1_insight", "L2_facts", "L3_sops", "wiki")
TEXT_SUFFIXES = (".md", ".txt", ".json", ".jsonl")
KEEL_AUTHOR = "keel"


class KeelMemoryStore:
    def __init__(self, *, repo_memory: Path, user_memory: Path, projects: Path):
        self.repo_memory = Path(repo_memory)
        self.user_memory = Path(user_memory)
        self.projects = Path(projects)
        self.episodes = self.user_memory / "episodes" / "sessions.jsonl"
        self._lock = threading.RLock()
        self._keys: set[str] = set()
        self._offset = 0

    # -- write ---------------------------------------------------------------------------

    def put(self, record: MemoryRecord) -> bool:
        with self._lock:
            self._refresh_keys()
            if record.idempotency_key in self._keys:
                return False
            row = {
                "ts": record.provenance.recorded_at.astimezone().replace(tzinfo=None).isoformat(timespec="seconds"),
                "kind": "memory",
                "project": record.scope.key if record.scope.kind is ScopeKind.PROJECT else None,
                "tags": [],
                "summary": record.content,
                "record": {
                    "id": record.id,
                    "scope_kind": record.scope.kind.value,
                    "scope_key": record.scope.key,
                    "author_id": record.provenance.author_id,
                    "source": record.provenance.source,
                    "recorded_at": record.provenance.recorded_at.isoformat(),
                    "visibility": record.visibility.value,
                    "idempotency_key": record.idempotency_key,
                },
            }
            self.episodes.parent.mkdir(parents=True, exist_ok=True)
            with self.episodes.open("ab") as handle:
                handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            self._keys.add(record.idempotency_key)
            return True

    def _refresh_keys(self) -> None:
        if not self.episodes.exists():
            return
        with self.episodes.open("rb") as handle:
            handle.seek(self._offset)
            data = handle.read()
        end = data.rfind(b"\n") + 1
        for line in data[:end].splitlines():
            key = (_loads(line).get("record") or {}).get("idempotency_key")
            if key:
                self._keys.add(key)
        self._offset += end

    # -- read ----------------------------------------------------------------------------

    def recall(
        self, *, scopes: AbstractSet[MemoryScope], reader_id: str, text: str = "", limit: int = 20
    ) -> Sequence[MemoryRecord]:
        needle = text.lower()
        found = [
            r for r in self._episode_records(scopes)
            if (r.visibility is Visibility.SHARED or r.provenance.author_id == reader_id) and needle in r.content.lower()
        ]
        found.sort(key=lambda r: (r.provenance.recorded_at, r.id), reverse=True)
        found = found[: max(limit, 0)]
        # Files are read lazily, newest first, and only while they can still make the cut.
        for mtime, path, scope in self._file_candidates(scopes):
            if len(found) >= max(limit, 0) and (not found or mtime < found[-1].provenance.recorded_at):
                break
            record = self._file_record(mtime, path, scope)
            if record is not None and needle in record.content.lower():
                found.append(record)
                found.sort(key=lambda r: (r.provenance.recorded_at, r.id), reverse=True)
                found = found[: max(limit, 0)]
        return tuple(found)

    def _episode_records(self, scopes: AbstractSet[MemoryScope]) -> list[MemoryRecord]:
        if not scopes or not self.episodes.exists():
            return []
        records = []
        with self._lock:
            lines = self.episodes.read_bytes().splitlines(keepends=True)
        for number, line in enumerate(lines, 1):
            if not line.endswith(b"\n"):
                continue  # torn trailing write
            record = _episode_to_record(_loads(line), number)
            if record is not None and record.scope in scopes:
                records.append(record)
        return records

    def _file_candidates(self, scopes: AbstractSet[MemoryScope]) -> list[tuple[datetime, Path, MemoryScope]]:
        """(modified, path, scope) for every file the scopes cover, newest first."""
        paths: list[tuple[Path, MemoryScope]] = []
        if GLOBAL_SCOPE in scopes:
            for root in (self.user_memory, self.repo_memory):
                for layer in GLOBAL_LAYERS:
                    paths += [(p, GLOBAL_SCOPE) for p in _text_files(root / layer)]
        for scope in scopes:
            if scope.kind is ScopeKind.PROJECT and scope.key not in ("", ".", "..") and not {"/", "\\"} & set(scope.key):
                paths += [(p, scope) for p in _text_files(self.projects / scope.key)]
        dated = []
        seen: set[Path] = set()  # the data dir can be the repo itself: list each file once
        for path, scope in paths:
            try:
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                dated.append((_mtime(path), path, scope))
            except OSError:
                continue
        dated.sort(key=lambda item: (item[0], item[1].as_posix()), reverse=True)
        return dated

    def _file_record(self, mtime: datetime, path: Path, scope: MemoryScope) -> MemoryRecord | None:
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        if not content.strip():
            return None
        rel = self._relative(path)
        return MemoryRecord(
            id=f"file:{rel}", scope=scope, content=content,
            provenance=Provenance(author_id=KEEL_AUTHOR, source=rel, recorded_at=mtime),
            visibility=Visibility.SHARED, idempotency_key=f"file:{rel}",
        )

    def _relative(self, path: Path) -> str:
        """`data:<path under the data dir>` or `repo:<path under the repo>`, so ids never collide."""
        for label, base in (("data", self.projects.parent), ("repo", self.repo_memory.parent)):
            try:
                return f"{label}:{path.resolve().relative_to(base.resolve()).as_posix()}"
            except ValueError:
                continue
        return path.as_posix()


def _loads(line: bytes) -> dict:
    try:
        row = json.loads(line)
    except ValueError:
        return {}
    return row if isinstance(row, dict) else {}


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _text_files(root: Path):
    if not root.is_dir():
        return []
    return [p for p in root.rglob("*") if p.is_file() and p.suffix in TEXT_SUFFIXES]


def _episode_to_record(row: dict, line_number: int) -> MemoryRecord | None:
    content = row.get("summary")
    if not isinstance(content, str) or not content.strip():
        return None
    meta = row.get("record")
    try:
        if isinstance(meta, dict):
            return MemoryRecord(
                id=meta["id"], scope=MemoryScope(kind=ScopeKind(meta["scope_kind"]), key=meta["scope_key"]), content=content,
                provenance=Provenance(author_id=meta["author_id"], source=meta["source"], recorded_at=datetime.fromisoformat(meta["recorded_at"])),
                visibility=Visibility(meta["visibility"]), idempotency_key=meta["idempotency_key"],
            )
        project = row.get("project")
        scope = MemoryScope(kind=ScopeKind.PROJECT, key=project) if isinstance(project, str) and project else GLOBAL_SCOPE
        return MemoryRecord(
            id=f"episode:{line_number}", scope=scope, content=content,
            provenance=Provenance(
                author_id=KEEL_AUTHOR, source=f"episode:{row.get('kind') or 'session'}",
                recorded_at=datetime.fromisoformat(row["ts"]).astimezone(timezone.utc),
            ),
            visibility=Visibility.SHARED, idempotency_key=f"episode:{line_number}",
        )
    except (KeyError, ValueError, TypeError):
        return None  # a line this adapter cannot read stays invisible, as it is to read_episodes


def default_store() -> KeelMemoryStore:
    from . import memory

    return KeelMemoryStore(repo_memory=memory._REPO_MEM, user_memory=memory._USER_MEM, projects=memory.PROJECTS)
