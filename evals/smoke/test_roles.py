"""Roles in agents/*.md are parsed into RoleSpec and drive the system prompt."""
from __future__ import annotations

import queue
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fei2_agent_core import RoleSpec

from core.roles import AGENTS_DIR, DEFAULT_ROLE, load_roles, role_prompt_section
from core.runtime import Runtime, get_system_prompt


class RoleLoadingTests(unittest.TestCase):
    def test_every_agents_file_becomes_a_role_spec(self):
        roles = load_roles()
        self.assertEqual(set(roles), {p.stem for p in AGENTS_DIR.glob("*.md")})
        for role_id, role in roles.items():
            self.assertIsInstance(role.spec, RoleSpec)
            self.assertEqual(role.spec.id, role_id)
            self.assertTrue(role.spec.title and role.spec.mission and role.text)

    def test_spec_fields_come_from_the_file(self):
        scribe = load_roles()["meeting_scribe"]
        self.assertEqual(scribe.spec.title, "Meeting scribe")
        self.assertTrue(scribe.spec.mission.startswith("You turn raw meeting input"))
        self.assertNotIn("\n", scribe.spec.mission)
        self.assertIn("## Input shape", scribe.text)
        self.assertNotIn("# Meeting scribe", scribe.text.splitlines()[0])

    def test_missing_directory_or_role_yields_no_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_roles(Path(tmp) / "nope"), {})
            self.assertEqual(role_prompt_section("orchestrator", Path(tmp)), "")

    def test_a_file_without_heading_falls_back_to_the_stem(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "qa_bot.md").write_text("Check things.\n", encoding="utf-8")
            role = load_roles(Path(tmp))["qa_bot"]
        self.assertEqual((role.spec.title, role.spec.mission), ("Qa bot", "Check things."))


class SystemPromptTests(unittest.TestCase):
    def test_orchestrator_is_the_default_role(self):
        prompt = get_system_prompt()
        self.assertEqual(DEFAULT_ROLE, "orchestrator")
        self.assertIn("## Active Role: Orchestrator", prompt)
        self.assertIn("Route each request to the smallest reliable workflow.", prompt)
        self.assertLess(prompt.index("# Role: Harness Orchestrator"), prompt.index("## Active Role"))

    def test_selected_role_replaces_the_default_in_the_prompt(self):
        prompt = get_system_prompt("reviewer")
        self.assertIn("## Active Role: Reviewer", prompt)
        self.assertIn("Independently verify that the intended outcome", prompt)
        self.assertNotIn("smallest reliable workflow", prompt)


class RoleSlashCommandTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()
        self.q: queue.Queue = queue.Queue()

    def _run(self, raw: str) -> str:
        self.assertIsNone(self.runtime._handle_slash(raw, self.q))
        return self.q.get_nowait()["done"]

    def test_default_then_select_then_reject_unknown(self):
        self.assertEqual(self.runtime.role_id, "orchestrator")
        self.assertIn("* orchestrator", self._run("/role"))
        self.assertIn("Active role: planner", self._run("/role planner"))
        self.assertEqual(self.runtime.role_id, "planner")
        self.assertIn("Unknown role 'ghost'", self._run("/role ghost"))
        self.assertEqual(self.runtime.role_id, "planner")


if __name__ == "__main__":
    unittest.main()
