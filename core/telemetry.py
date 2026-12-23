"""File-backed cost and evidence logs (JSONL under `<data dir>/events/`).

`JsonlCostSink` is a `fei2_agent_core.CostSink`: `record` is idempotent by `idempotency_key`.
`JsonlEvidenceLog` stores `EvidenceEvent`s the same way (the core defines no evidence sink).
Both are append-only; a torn trailing line is ignored until it is completed.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from fei2_agent_core import CostEvent, EvidenceEvent, EvidenceOutcome
from fei2_agent_core.llm import estimate_cost

UNPRICED_PROVIDERS = frozenset({"echo"})  # test backend: tokens are counted, nothing is charged
# CostEvent has no "unknown" field, so a call whose provider reported no usage (e.g. Kiro ACP) is recorded
# with this unit instead of "tokens": units and amount are 0 only because they are unknown.
UNREPORTED_UNIT = "usage-unreported"


class _KeyedJsonl:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._keys: set[str] = set()
        self._offset = 0

    def _complete_lines(self, start: int) -> tuple[list[dict], int]:
        if not self.path.exists():
            return [], start
        with self.path.open("rb") as handle:
            handle.seek(start)
            data = handle.read()
        end = data.rfind(b"\n") + 1
        rows = []
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and "idempotency_key" in row:
                rows.append(row)
        return rows, start + end

    def _append(self, row: dict) -> bool:
        with self._lock:
            rows, self._offset = self._complete_lines(self._offset)
            self._keys.update(r["idempotency_key"] for r in rows)
            if row["idempotency_key"] in self._keys:
                return False
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as handle:
                handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            self._keys.add(row["idempotency_key"])
            return True

    def _rows(self) -> list[dict]:
        with self._lock:
            return self._complete_lines(0)[0]


def _utc(value: str) -> datetime:
    return datetime.fromisoformat(value)


class JsonlCostSink(_KeyedJsonl):
    def record(self, event: CostEvent) -> bool:
        return self._append({
            "id": event.id, "provider": event.provider, "unit": event.unit,
            "units": str(event.units), "amount": str(event.amount), "currency": event.currency,
            "occurred_at": event.occurred_at.isoformat(), "idempotency_key": event.idempotency_key,
            "work_item_id": event.work_item_id, "seat_id": event.seat_id,
        })

    def events(self) -> tuple[CostEvent, ...]:
        seen: set[str] = set()
        events = []
        for row in self._rows():
            if row["idempotency_key"] in seen:
                continue
            seen.add(row["idempotency_key"])
            events.append(CostEvent(
                id=row["id"], provider=row["provider"], unit=row["unit"], units=Decimal(row["units"]),
                amount=Decimal(row["amount"]), currency=row["currency"], occurred_at=_utc(row["occurred_at"]),
                idempotency_key=row["idempotency_key"], work_item_id=row.get("work_item_id"), seat_id=row.get("seat_id"),
            ))
        return tuple(events)


class JsonlEvidenceLog(_KeyedJsonl):
    def record(self, event: EvidenceEvent) -> bool:
        return self._append({
            "id": event.id, "kind": event.kind, "subject_id": event.subject_id, "actor_id": event.actor_id,
            "outcome": event.outcome.value, "occurred_at": event.occurred_at.isoformat(),
            "idempotency_key": event.idempotency_key, "detail": event.detail,
        })

    def events(self) -> tuple[EvidenceEvent, ...]:
        seen: set[str] = set()
        events = []
        for row in self._rows():
            if row["idempotency_key"] in seen:
                continue
            seen.add(row["idempotency_key"])
            events.append(EvidenceEvent(
                id=row["id"], kind=row["kind"], subject_id=row["subject_id"], actor_id=row["actor_id"],
                outcome=EvidenceOutcome(row["outcome"]), occurred_at=_utc(row["occurred_at"]),
                idempotency_key=row["idempotency_key"], detail=row.get("detail", ""),
            ))
        return tuple(events)


class CostRecorder:
    """`LLMClient.on_call` hook: one `CostEvent` per model call, priced with the core's table."""

    def __init__(self, sink, session_id: str):
        self.sink = sink
        self.session_id = session_id
        self._lock = threading.Lock()
        self._seq = 0
        self.calls = 0
        self.tokens = 0
        self.unknown_calls = 0  # calls whose provider reported no usage (e.g. Kiro ACP): cost unknown, not $0
        self.total = Decimal(0)

    def __call__(self, response) -> None:
        provider = getattr(response, "provider", "")
        if not provider:
            return  # no model call was made (e.g. a transport error reported as text)
        tokens = response.input_tokens + response.output_tokens
        unknown = tokens == 0 and provider not in UNPRICED_PROVIDERS
        usd = 0.0 if unknown or provider in UNPRICED_PROVIDERS else estimate_cost(response.model, response.input_tokens, response.output_tokens)
        with self._lock:
            self._seq += 1
            event = CostEvent(
                id=uuid.uuid4().hex, provider=provider, unit=UNREPORTED_UNIT if unknown else "tokens", units=Decimal(tokens),
                amount=Decimal(str(usd)).quantize(Decimal("0.00000001")), currency="USD",
                occurred_at=datetime.now(timezone.utc), idempotency_key=f"{self.session_id}:{self._seq}",
                work_item_id=f"keel-session:{self.session_id}",
            )
            if self.sink.record(event):
                self.calls += 1
                self.tokens += tokens
                self.unknown_calls += unknown
                self.total += event.amount


class EvidenceRecorder:
    def __init__(self, log: JsonlEvidenceLog, session_id: str):
        self.log = log
        self.session_id = session_id
        self._lock = threading.Lock()
        self._seq = 0

    def tool_outcome(self, tool: str, project: str | None, outcome: EvidenceOutcome, actor: str, detail: str = "") -> None:
        with self._lock:
            self._seq += 1
            seq = self._seq
        self.log.record(EvidenceEvent(
            id=uuid.uuid4().hex, kind=f"tool.{tool}", subject_id=f"project:{project}" if project else "keel:unscoped",
            actor_id=actor, outcome=outcome, occurred_at=datetime.now(timezone.utc),
            idempotency_key=f"{self.session_id}:{seq}", detail=detail[:300],
        ))
