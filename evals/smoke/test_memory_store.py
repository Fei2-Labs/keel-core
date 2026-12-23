"""Keel's file memory behind fei2_agent_core.MemoryStore; the on-disk layout stays as it is."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fei2_agent_core import MemoryRecord, MemoryScope, Provenance, ScopeKind, Visibility
from fei2_agent_core.testing import MEMORY_STORE_CHECKS

from core import memory as keel_memory
from core.memory_store import GLOBAL_SCOPE, KeelMemoryStore

PROJECT = lambda slug: MemoryScope(kind=ScopeKind.PROJECT, key=slug)
NOW = datetime.now(timezone.utc)


def store_at(base: Path) -> KeelMemoryStore:
    return KeelMemoryStore(repo_memory=base / "repo" / "memory", user_memory=base / "Keel" / "memory", projects=base / "Keel" / "projects")


def record(key: str, scope: MemoryScope, content: str = "", *, author="a1", visibility=Visibility.SHARED, at=NOW) -> MemoryRecord:
    return MemoryRecord(
        id=f"m-{key}", scope=scope, content=content or f"fact {key}",
        provenance=Provenance(author_id=author, source="test", recorded_at=at), visibility=visibility, idempotency_key=key,
    )


def snapshot(base: Path) -> dict[str, str]:
    return {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(base.rglob("*")) if p.is_file()}


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def write(self, rel: str, text: str) -> Path:
        path = self.base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class MemoryStoreContractTests(TempCase):
    def test_core_memory_store_contract_kit(self):
        counter = iter(range(1000))
        for name, check in MEMORY_STORE_CHECKS.items():
            with self.subTest(name):
                check(lambda: store_at(self.base / f"kit-{next(counter)}"))


class ExistingLayoutTests(TempCase):
    def setUp(self):
        super().setUp()
        self.write("repo/memory/L0_meta/sop.md", "# Memory SOP\nread before write")
        self.write("repo/memory/L1_insight/insight_index.md", "# Insight\nfirst insight about budgets")
        self.write("repo/memory/L2_facts/global_facts.md", "Fact: the fiscal year starts in April.")
        self.write("repo/memory/L3_sops/plan_sop.md", "# Plan SOP\nplan budgets early")
        self.write("repo/memory/wiki/index.md", "# Wiki\nbudgets catalog")
        self.write("Keel/memory/L2_facts/global_facts.md", "User fact: prefers Friday status reports.")
        self.write("Keel/projects/alpha/brief.md", "# Alpha\nlaunch the budget tool")
        self.write("Keel/projects/alpha/notes/kickoff.md", "kickoff notes")
        self.write("Keel/projects/beta/brief.md", "# Beta\nsecret beta budget")
        episodes = [
            {"ts": "2026-01-02T10:00:00", "kind": "session", "project": "alpha", "tags": [], "summary": "alpha episode"},
            {"ts": "2026-01-03T10:00:00", "kind": "ingest", "project": None, "tags": [], "summary": "global episode"},
            {"ts": "2026-01-04T10:00:00", "kind": "session", "project": "beta", "tags": [], "summary": "beta episode"},
        ]
        self.write("Keel/memory/episodes/sessions.jsonl", "\n".join(json.dumps(e) for e in episodes) + "\nnot json\n")
        self.store = store_at(self.base)

    def contents(self, scopes, **kw):
        return {r.id: r.content for r in self.store.recall(scopes=scopes, reader_id="r", limit=50, **kw)}

    def test_global_scope_covers_the_layers_wiki_and_project_less_episodes(self):
        found = self.contents({GLOBAL_SCOPE})
        self.assertEqual(
            {i.split(":", 1)[1] for i in found if i.startswith("file:")},
            {
                "repo:memory/L0_meta/sop.md", "repo:memory/L1_insight/insight_index.md", "repo:memory/L2_facts/global_facts.md",
                "repo:memory/L3_sops/plan_sop.md", "repo:memory/wiki/index.md", "data:memory/L2_facts/global_facts.md",
            },
        )
        self.assertEqual([c for i, c in found.items() if i.startswith("episode:")], ["global episode"])
        self.assertTrue(all("beta" not in c and "alpha" not in c for c in found.values()))

    def test_project_scope_covers_that_projects_files_and_episodes_only(self):
        found = self.contents({PROJECT("alpha")})
        self.assertEqual(
            {i for i in found if i.startswith("file:")},
            {"file:data:projects/alpha/brief.md", "file:data:projects/alpha/notes/kickoff.md"},
        )
        self.assertIn("alpha episode", found.values())
        self.assertFalse(any("beta" in c for c in found.values()))

    def test_text_filter_and_newest_first_across_files_and_episodes(self):
        found = self.store.recall(scopes={GLOBAL_SCOPE, PROJECT("alpha")}, reader_id="r", text="BUDGET", limit=50)
        self.assertTrue(found and all("budget" in r.content.lower() for r in found))
        stamps = [r.provenance.recorded_at for r in found]
        self.assertEqual(stamps, sorted(stamps, reverse=True))
        self.assertEqual(len(self.store.recall(scopes={GLOBAL_SCOPE}, reader_id="r", limit=2)), 2)

    def test_legacy_episodes_get_keel_provenance(self):
        (episode,) = [r for r in self.store.recall(scopes={PROJECT("alpha")}, reader_id="r") if r.id.startswith("episode:")]
        self.assertEqual((episode.provenance.author_id, episode.provenance.source, episode.visibility), ("keel", "episode:session", Visibility.SHARED))

    def test_project_key_cannot_walk_out_of_the_projects_dir(self):
        self.assertEqual(self.store.recall(scopes={PROJECT("../repo")}, reader_id="r"), ())

    def test_put_changes_no_layer_or_project_file_and_survives_a_restart(self):
        before = snapshot(self.base)
        episodes = self.base / "Keel" / "memory" / "episodes" / "sessions.jsonl"
        untouched = {k: v for k, v in before.items() if not k.endswith("sessions.jsonl")}
        self.assertTrue(self.store.put(record("k1", PROJECT("alpha"), "decided to ship on Friday")))
        after = snapshot(self.base)
        self.assertEqual({k: v for k, v in after.items() if not k.endswith("sessions.jsonl")}, untouched)
        self.assertEqual(sum(1 for _ in episodes.open()), 5)  # one appended line

        reopened = store_at(self.base)
        self.assertFalse(reopened.put(record("k1", PROJECT("alpha"), "changed")))
        (hit,) = reopened.recall(scopes={PROJECT("alpha")}, reader_id="r", text="ship on friday")
        self.assertEqual((hit.id, hit.provenance.author_id, hit.provenance.source), ("m-k1", "a1", "test"))

    def test_put_appends_a_line_keel_s_own_episode_readers_understand(self):
        episodes = self.base / "Keel" / "memory" / "episodes" / "sessions.jsonl"
        self.store.put(record("k1", PROJECT("alpha"), "kept in L4"))
        self.store.put(record("k2", MemoryScope(kind=ScopeKind.ROLE, key="reviewer"), "role note"))
        with patch.object(keel_memory, "EPISODES", episodes):
            episodes_seen = keel_memory.read_episodes(limit=10)
            alpha = keel_memory.read_episodes(limit=10, project="alpha")
        self.assertIn("kept in L4", [e["summary"] for e in episodes_seen])
        self.assertEqual([e["summary"] for e in alpha if e.get("kind") == "memory"], ["kept in L4"])
        # a role-scoped record is recalled only when that scope is asked for
        self.assertEqual(self.store.recall(scopes={GLOBAL_SCOPE}, reader_id="r", text="role note"), ())
        self.assertEqual(len(self.store.recall(scopes={MemoryScope(kind=ScopeKind.ROLE, key="reviewer")}, reader_id="r")), 1)

    def test_private_records_stay_with_their_author(self):
        self.store.put(record("p1", PROJECT("alpha"), "private thought", author="me", visibility=Visibility.PRIVATE))
        self.assertEqual(len(self.store.recall(scopes={PROJECT("alpha")}, reader_id="me", text="private thought")), 1)
        self.assertEqual(self.store.recall(scopes={PROJECT("alpha")}, reader_id="you", text="private thought"), ())

    def test_keel_s_own_search_and_tools_are_unaffected_by_stored_records(self):
        episodes = self.base / "Keel" / "memory" / "episodes" / "sessions.jsonl"
        self.store.put(record("k1", GLOBAL_SCOPE, "zebra-crossing note"))
        with patch.object(keel_memory, "_USER_MEM", self.base / "Keel" / "memory"), \
                patch.object(keel_memory, "_REPO_MEM", self.base / "repo" / "memory"), \
                patch.object(keel_memory, "PROJECTS", self.base / "Keel" / "projects"):
            hits = keel_memory.search_memory("zebra-crossing", layers=("L4_episodes", "episodes"))
        self.assertTrue(any(h["path"].endswith("sessions.jsonl") for h in hits))
        self.assertTrue(episodes.exists())


class BundledDataTests(TempCase):
    def test_bundled_example_project_and_reference_memory_are_readable(self):
        shutil.copytree(ROOT / "projects" / "example-alpha-launch", self.base / "Keel" / "projects" / "example-alpha-launch")
        store = KeelMemoryStore(repo_memory=ROOT / "memory", user_memory=self.base / "Keel" / "memory", projects=self.base / "Keel" / "projects")
        project = store.recall(scopes={PROJECT("example-alpha-launch")}, reader_id="r", limit=50)
        self.assertIn("file:data:projects/example-alpha-launch/brief.md", {r.id for r in project})
        layers = {r.id.split("/")[1] for r in store.recall(scopes={GLOBAL_SCOPE}, reader_id="r", limit=500) if r.id.startswith("file:repo:")}
        self.assertGreaterEqual(layers, {"L0_meta", "L1_insight", "L2_facts", "L3_sops", "wiki"})

    def test_runtime_exposes_the_store(self):
        from core.runtime import Runtime

        self.assertIsInstance(Runtime().memory, KeelMemoryStore)


if __name__ == "__main__":
    unittest.main()
