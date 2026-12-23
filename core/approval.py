"""Approval policy for side effects, on top of `fei2_agent_core.decide_approval`.

Every tool the handler is about to run gets a risk tier:

  auto            reads and in-memory bookkeeping
  notify_after    writes inside the data dir (or `approval.write_roots`); runs, then is reported
  approve_before  code execution, writes anywhere else, external (MCP) calls, anything unclassified

`decide_approval` turns the tier (plus the configured cost thresholds) into a `PolicyDecision`.
An action that needs approval does not run: it is parked as pending and surfaced through
Keel's `ask_user` interruption; `/approve` grants exactly that action (same tool, same
material) for the next task only.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from fei2_agent_core import ApprovalThresholds, PolicyDecision, PolicyOutcome, RiskTier, decide_approval

AUTO_TOOLS = frozenset({
    "file_read", "search_memory", "list_projects", "list_skills", "list_mcp_servers",
    "activate_skill", "update_working_checkpoint", "start_long_term_update",
    "ask_user", "no_tool", "bad_json",
})
CODE_TOOLS = frozenset({"code_run"})
PATH_WRITE_TOOLS = frozenset({"file_write", "file_patch"})
PROJECT_WRITE_TOOLS = frozenset({
    "new_project", "onboard_project", "log_decision", "log_meeting", "update_tasks",
    "status_report", "raid_review", "generate_ppt", "generate_excel", "generate_gantt",
    "generate_risk_matrix",
})
SKILL_WRITE_TOOLS = frozenset({"create_skill", "delete_skill"})
NOTIFY_TOOLS = frozenset({"spawn_subagent"})  # the subagent's own actions are gated in its process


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
    def __init__(self, *, write_roots, projects_dir, skills_dir, thresholds: ApprovalThresholds | None = None, overrides: dict | None = None):
        self.write_roots = [Path(r).expanduser().resolve() for r in write_roots]
        self.projects_dir = Path(projects_dir)
        self.skills_dir = Path(skills_dir)
        self.thresholds = thresholds or ApprovalThresholds(auto_max_cost=0, notify_max_cost=0)
        self.overrides = dict(overrides or {})

    @classmethod
    def from_config(cls, approval_cfg: dict, *, data_root, projects_dir, skills_dir) -> "ApprovalPolicy":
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
        )

    def _inside(self, path: Path) -> bool:
        resolved = Path(path).resolve()
        return any(resolved.is_relative_to(root) for root in self.write_roots)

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
        if tool in NOTIFY_TOOLS:
            return RiskTier.NOTIFY_AFTER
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


@dataclass
class Held:
    summary: str
    retry: str  # how to ask the model to redo the exact action once approved


class ApprovalGate:
    """Policy plus the pending / granted state that survives from one task to the next."""

    def __init__(self, policy: ApprovalPolicy):
        self.policy = policy
        self.pending: dict[str, Held] = {}
        self.granted: set[str] = set()

    def admit(self, verdict: Verdict, summary: str, retry: str) -> bool:
        """May this action run now? A held action is parked and never runs."""
        outcome = verdict.outcome
        if outcome in (PolicyOutcome.ALLOW, PolicyOutcome.ALLOW_THEN_NOTIFY):
            return True
        if outcome is PolicyOutcome.NEEDS_APPROVAL:
            if verdict.fingerprint in self.granted:
                self.granted.discard(verdict.fingerprint)
                return True
            self.pending[verdict.fingerprint] = Held(summary, retry)
        return False

    def approve_pending(self) -> list[Held]:
        held = list(self.pending.values())
        self.granted.update(self.pending)
        self.pending.clear()
        return held

    def deny_pending(self) -> int:
        count = len(self.pending)
        self.pending.clear()
        return count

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
