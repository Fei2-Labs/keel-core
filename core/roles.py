"""Role files in `agents/*.md`, parsed into `fei2_agent_core.RoleSpec`.

`RoleSpec` carries identity only (id, title, one-line mission). The role's prompt text is
Keel's own content and stays beside the spec in `Role`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fei2_agent_core import RoleSpec

AGENTS_DIR = Path(__file__).resolve().parent.parent / "agents"
DEFAULT_ROLE = "orchestrator"


@dataclass(frozen=True)
class Role:
    spec: RoleSpec
    text: str  # role body without the `# Title` heading


def parse_role(path: Path) -> Role:
    """id is the file stem, title the first `# ` heading, mission the first paragraph after it."""
    stem = path.stem
    title = stem.replace("_", " ").capitalize()
    body: list[str] = []
    seen_title = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not seen_title and line.startswith("# "):
            title = line[2:].strip() or title
            seen_title = True
            continue
        body.append(line)
    text = "\n".join(body).strip()
    mission = " ".join(text.split("\n\n", 1)[0].split())
    return Role(RoleSpec(id=stem, title=title, mission=mission), text)


def load_roles(agents_dir: Path = AGENTS_DIR) -> dict[str, Role]:
    if not agents_dir.is_dir():
        return {}
    return {role.spec.id: role for role in (parse_role(p) for p in sorted(agents_dir.glob("*.md")))}


def role_prompt_section(role_id: str, agents_dir: Path = AGENTS_DIR) -> str:
    role = load_roles(agents_dir).get(role_id)
    if role is None:
        return ""
    return f"\n## Active Role: {role.spec.title}\n{role.text}"
