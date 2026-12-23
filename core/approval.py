"""Approval policy for side effects, on top of `fei2_agent_core.decide_approval`.

Every tool the handler is about to run gets a risk tier:

  auto            reads and in-memory bookkeeping
  notify_after    writes inside the data dir (or `approval.write_roots`); runs, then is reported
  approve_before  code execution, spawning subagents, writes anywhere else (including Keel's own
                  code tree and config, wherever the data dir is), external (MCP) calls, anything
                  unclassified

`decide_approval` turns the tier (plus the configured cost thresholds) into a `PolicyDecision`.
An action that needs approval does not run: it is parked as pending and surfaced through
Keel's `ask_user` interruption. `/pending` shows the full payload; `/approve <id>` grants exactly
that action (same tool, same material) for the next task only.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import secrets
import site
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from fei2_agent_core import ApprovalThresholds, PolicyDecision, PolicyOutcome, RiskTier, decide_approval

AUTO_TOOLS = frozenset({
    "file_read", "search_memory", "list_projects", "list_skills", "list_mcp_servers",
    "activate_skill", "update_working_checkpoint", "start_long_term_update",
    "ask_user", "no_tool", "bad_json",
})
PROCESS_TOOLS = frozenset({"code_run", "spawn_subagent"})  # run code, directly or in a fresh Keel process
PATH_WRITE_TOOLS = frozenset({"file_write", "file_patch"})
PROJECT_WRITE_TOOLS = frozenset({
    "new_project", "onboard_project", "log_decision", "log_meeting", "update_tasks",
    "status_report", "raid_review", "generate_ppt", "generate_excel", "generate_gantt",
    "generate_risk_matrix",
})
SKILL_WRITE_TOOLS = frozenset({"create_skill", "delete_skill"})

CODE_ROOT = Path(__file__).resolve().parent.parent  # Keel's own source / install tree
CODE_ROOT_DATA_DIRS = ("projects", "memory", "skills", "events", "temp")  # data that may live inside it (dev checkouts)
PREVIEW_CHARS = 160


def default_protected_roots() -> list[Path]:
    """Places whose contents become code or policy: never a notify-after write target."""
    from .config import CONFIG_DIR

    roots = [CODE_ROOT, CONFIG_DIR, Path(sys.prefix), Path(sys.base_prefix), *map(Path, site.getsitepackages())]
    try:
        roots.append(Path(site.getusersitepackages()))
    except Exception:
        pass
    return [r.resolve() for r in roots]


@dataclass(frozen=True)
class Verdict:
    tool: str
    tier: str
    decision: PolicyDecision
    fingerprint: str

    @property
    def outcome(self) -> PolicyOutcome:
        return self.decision.effective_outcome


class ApprovalPolicy:
    def __init__(
        self, *, write_roots, projects_dir, skills_dir, thresholds: ApprovalThresholds | None = None,
        overrides: dict | None = None, code_root=None, protected_roots=None,
    ):
        self.write_roots = [Path(r).expanduser().resolve() for r in write_roots]
        self.projects_dir = Path(projects_dir)
        self.skills_dir = Path(skills_dir)
        self.code_root = Path(code_root or CODE_ROOT).resolve()
        self.protected_roots = [Path(r).resolve() for r in (default_protected_roots() if protected_roots is None else protected_roots)]
        if self.code_root not in self.protected_roots:
            self.protected_roots.append(self.code_root)
        # Data that sits inside the code tree (a dev checkout used as the data dir) stays writable.
        self.code_data_dirs = [self.code_root / d for d in CODE_ROOT_DATA_DIRS] + [
            self.projects_dir.resolve(), self.skills_dir.resolve(),
            *(r / d for r in self.write_roots[:1] for d in CODE_ROOT_DATA_DIRS),
        ]
        self.thresholds = thresholds or ApprovalThresholds(auto_max_cost=0, notify_max_cost=0)
        self.overrides = dict(overrides or {})

    @classmethod
    def from_config(cls, approval_cfg: dict, *, data_root, projects_dir, skills_dir, code_root=None, protected_roots=None) -> "ApprovalPolicy":
        """`approval_cfg` is the `approval` object of the Keel config (all keys optional)."""
        limits = approval_cfg.get("thresholds") or {}

        def limit(key):
            try:
                return float(limits.get(key, 0))
            except (TypeError, ValueError):
                return 0.0  # unreadable limit: the strictest one

        return cls(
            write_roots=[data_root, *(approval_cfg.get("write_roots") or [])],
            projects_dir=projects_dir,
            skills_dir=skills_dir,
            thresholds=ApprovalThresholds(auto_max_cost=limit("auto_max_cost"), notify_max_cost=limit("notify_max_cost")),
            overrides=approval_cfg.get("tiers") or {},
            code_root=code_root,
            protected_roots=protected_roots,
        )

    def _protected(self, resolved: Path) -> bool:
        if ".git" in resolved.parts:
            return True
        for root in self.protected_roots:
            if resolved.is_relative_to(root):
                if root == self.code_root and any(resolved.is_relative_to(d) for d in self.code_data_dirs):
                    continue
                return True
        return False

    def _inside(self, path: Path) -> bool:
        resolved = Path(path).resolve()
        return any(resolved.is_relative_to(root) for root in self.write_roots) and not self._protected(resolved)

    def _write_targets(self, tool: str, args: dict, cwd: Path) -> list[Path]:
        if tool in PATH_WRITE_TOOLS:
            return [Path(cwd) / str(args.get("path") or "")]
        if tool in PROJECT_WRITE_TOOLS:
            return [self.projects_dir / str(args.get("project") or args.get("slug") or "")]
        return [self.skills_dir / str(args.get("name") or "")]

    def tier_for(self, tool: str, args: dict, cwd: Path) -> str:
        if tool in self.overrides:
            return self.overrides[tool]
        if tool in AUTO_TOOLS:
            return RiskTier.AUTO
        if tool in PROCESS_TOOLS:
            return RiskTier.APPROVE_BEFORE
        if tool in PATH_WRITE_TOOLS | PROJECT_WRITE_TOOLS | SKILL_WRITE_TOOLS:
            inside = all(self._inside(t) for t in self._write_targets(tool, args, cwd))
            return RiskTier.NOTIFY_AFTER if inside else RiskTier.APPROVE_BEFORE
        return RiskTier.APPROVE_BEFORE  # code, external (mcp__*) and anything unclassified

    def decide(self, tier, *, estimated_cost=0, thresholds: ApprovalThresholds | None = None, paid: bool = False) -> PolicyDecision:
        return decide_approval(tier, estimated_cost=estimated_cost, thresholds=thresholds or self.thresholds, paid=paid)

    def evaluate(self, tool: str, args: dict, *, cwd: Path, material: str) -> Verdict:
        tier = self.tier_for(tool, args, cwd)
        decision = self.decide(tier)
        fingerprint = hashlib.sha256(f"{tool}\0{material}".encode("utf-8")).hexdigest()
        return Verdict(tool, str(getattr(tier, "value", tier)), decision, fingerprint)


def visible_text(text: str) -> str:
    """`text` with every control and invisible character shown as `⟦U+XXXX⟧` (newline and tab stay).

    Model-supplied code and paths are shown to a human who is asked to approve them: an ESC sequence
    (conceal / cursor moves), a bidi override or a zero-width character must not be able to hide or
    reorder what will run. Covers control (Cc), format (Cf: bidi, zero-width, tag characters,
    BOM, soft hyphen) and line/paragraph separator characters.
    """
    return "".join(
        ch if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Zl", "Zp") else f"⟦U+{ord(ch):04X}⟧"
        for ch in text
    )


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    """The start of `text`, with an explicit marker when it is cut (never a silent truncation)."""
    flat = text.strip().replace("\n", " ")
    if len(text) <= limit:
        return flat
    return f"{flat[:limit]} …⟦TRUNCATED: showing {limit} of {len(text):,} chars; /pending shows all⟧"


@dataclass
class ApprovalDetails:
    """What the human is asked to approve: a short summary plus the complete payload."""
    material: str  # what the approval is bound to
    summary: str  # one line, truncation marked
    retry: str  # how to ask the model to redo the exact action once approved
    payload: str  # everything that will run / be written, untruncated
    label: str = ""  # the action without its content preview, for the after-the-fact notice

    @classmethod
    def _shown(cls, material: str, summary: str, retry: str, payload: str, label: str) -> "ApprovalDetails":
        """What the human reads is made visible; `material` and `retry` stay exact."""
        return cls(material, visible_text(summary), retry, visible_text(payload), visible_text(label))

    @classmethod
    def build(cls, tool: str, args: dict, *, code: str = "", code_type: str = "", cwd: str = "", path: str = "", mode: str = "", content: str = "") -> "ApprovalDetails":
        if tool == "code_run":
            payload = f"tool: code_run\ntype: {code_type}\ncwd: {cwd}\nlength: {len(code):,} chars\n--- code ---\n{code}"
            retry = f"Call code_run with type={code_type}, cwd={cwd} and this exact code:\n```{code_type}\n{code}\n```"
            return cls._shown(f"{code_type}\0{cwd}\0{code}", f"code_run ({code_type}) in {cwd}: {preview(code)}", retry, payload, f"code_run ({code_type}) in {cwd}")
        if tool == "file_write":
            size = len(content.encode("utf-8"))
            payload = f"tool: file_write\npath: {path}\nmode: {mode}\nlength: {size:,} bytes\n--- content ---\n{content}"
            retry = f"Call file_write with path={path} and mode={mode}, and put this exact content in <file_content> tags:\n<file_content>\n{content}\n</file_content>"
            return cls._shown(f"{path}\0{mode}\0{content}", f"file_write ({mode}) {path} ({size:,} bytes): {preview(content)}", retry, payload, f"file_write ({mode}) {path} ({size:,} bytes)")
        shown = {k: v for k, v in args.items() if k != "_index"}
        flat = json.dumps(shown, ensure_ascii=False, sort_keys=True, default=str)
        pretty = json.dumps(shown, ensure_ascii=False, sort_keys=True, default=str, indent=2)
        payload = f"tool: {tool}\nlength: {len(flat):,} chars\n--- arguments ---\n{pretty}"
        if tool == "file_patch":
            diff = "".join(difflib.unified_diff(
                str(args.get("old_content", "")).splitlines(True), str(args.get("new_content", "")).splitlines(True),
                "old_content (must match the file exactly once)", "new_content",
            )) or "(old_content and new_content are identical)"
            payload = f"tool: file_patch\npath: {path}\nlength: {len(flat):,} chars\n--- diff ---\n{diff}\n--- arguments ---\n{pretty}"
        return cls._shown(flat, f"{tool} {preview(flat)}", f"Call {tool} with exactly these arguments: {flat}", payload, f"{tool} {flat[:160]}{'…' if len(flat) > 160 else ''}")


@dataclass
class Held:
    id: str  # random, shown only in the approval prompt: /approve must quote it
    tool: str
    fingerprint: str
    details: ApprovalDetails

    @property
    def summary(self) -> str:
        return self.details.summary

    @property
    def retry(self) -> str:
        return self.details.retry

    def describe(self) -> str:
        return f"[{self.id}] sha256 {self.fingerprint[:16]}\n{self.details.payload}"


class ApprovalGate:
    """Policy plus the pending / granted state that survives from one task to the next."""

    def __init__(self, policy: ApprovalPolicy):
        self.policy = policy
        self.pending: dict[str, Held] = {}  # fingerprint -> held action
        self.granted: set[str] = set()

    def admit(self, verdict: Verdict, details: ApprovalDetails) -> bool:
        """May this action run now? A held action is parked and never runs."""
        outcome = verdict.outcome
        if outcome in (PolicyOutcome.ALLOW, PolicyOutcome.ALLOW_THEN_NOTIFY):
            return True
        if outcome is PolicyOutcome.NEEDS_APPROVAL:
            if verdict.fingerprint in self.granted:
                self.granted.discard(verdict.fingerprint)
                return True
            if verdict.fingerprint not in self.pending:
                self.pending[verdict.fingerprint] = Held(secrets.token_hex(3), verdict.tool, verdict.fingerprint, details)
        return False

    def held_for(self, verdict: Verdict) -> Held | None:
        return self.pending.get(verdict.fingerprint)

    def approve(self, ids) -> tuple[list[Held], list[str]]:
        """Grant the held actions whose id is quoted; returns (approved, unknown ids)."""
        by_id = {h.id: h for h in self.pending.values()}
        approved, unknown = [], []
        for wanted in ids:
            held = by_id.get(wanted.strip().lower().lstrip("#[").rstrip("]"))
            if held is None:
                unknown.append(wanted)
            elif held not in approved:
                approved.append(held)
        for held in approved:
            self.granted.add(held.fingerprint)
            self.pending.pop(held.fingerprint, None)
        return approved, unknown

    def deny(self, ids=()) -> int:
        """Drop the quoted held actions, or all of them when none are quoted."""
        wanted = {i.strip().lower().lstrip("#[").rstrip("]") for i in ids}
        victims = [fp for fp, h in self.pending.items() if not wanted or h.id in wanted]
        for fp in victims:
            del self.pending[fp]
        return len(victims)

    def start_task(self) -> None:
        self.pending.clear()  # an approval request is only good for the very next answer

    def end_task(self) -> None:
        self.granted.clear()  # an approval is good for one task


def build_gate() -> ApprovalGate:
    from .config import get_approval_config, get_data_dir
    from .memory import PROJECTS

    data_dir = get_data_dir()
    policy = ApprovalPolicy.from_config(get_approval_config(), data_root=data_dir, projects_dir=PROJECTS, skills_dir=data_dir / "skills")
    return ApprovalGate(policy)
