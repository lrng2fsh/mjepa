"""Minimal JSON milestone status ledger with fail-closed status validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from .config import parse_json_strict
from .exceptions import ConfigError, GateError
from .provenance import atomic_write_json

VALID_STATUSES = frozenset(
    {
        "PLANNED",
        "IN_PROGRESS",
        "ENGINEERING_PASS",
        "SCIENTIFIC_PASS",
        "NEGATIVE_RESULT",
        "BLOCKED",
        "DEFERRED",
    }
)

PENDING_GATE = "PENDING"

APPROVED_GATE_VALUES = {
    "engineering": frozenset({"ENGINEERING_PASS"}),
    "scientific": frozenset({"SCIENTIFIC_PASS"}),
    "rights": frozenset({"RIGHTS_APPROVED"}),
}

GATE_STATUS_REQUIREMENTS = {
    "engineering": frozenset({"ENGINEERING_PASS", "SCIENTIFIC_PASS"}),
    "scientific": frozenset({"SCIENTIFIC_PASS"}),
    "rights": frozenset({"ENGINEERING_PASS", "SCIENTIFIC_PASS"}),
}

VALID_APPROVED_GATES = frozenset(
    {PENDING_GATE, "ENGINEERING_PASS", "SCIENTIFIC_PASS", "RIGHTS_APPROVED", "REJECTED", "BLOCKED"}
)


def validate_status_ledger(ledger: Any) -> dict[str, Any]:
    """Validate a minimal status ledger structure."""

    if not isinstance(ledger, dict):
        raise ConfigError("status ledger must be a JSON object")
    allowed_top = {"schema_version", "spec_version", "branch", "milestones", "approved_gates"}
    required_top = {"schema_version", "branch", "milestones", "approved_gates"}
    keys = set(ledger)
    missing = required_top - keys
    extra = keys - allowed_top
    if missing:
        raise ConfigError(f"status ledger missing fields: {sorted(missing)}")
    if extra:
        raise ConfigError(f"status ledger unknown fields: {sorted(extra)}")
    if not isinstance(ledger["branch"], str) or not ledger["branch"].strip():
        raise ConfigError("status ledger branch must be a non-empty string")
    milestones = ledger["milestones"]
    if not isinstance(milestones, dict) or not milestones:
        raise ConfigError("status ledger milestones must be a non-empty object")
    for milestone_id, entry in milestones.items():
        if not isinstance(milestone_id, str) or not isinstance(entry, dict):
            raise ConfigError("status ledger milestone entries must be objects")
        status = entry.get("status")
        if status not in VALID_STATUSES:
            raise ConfigError(f"invalid status for {milestone_id}: {status!r}")
        if entry.get("approved_gate") not in VALID_APPROVED_GATES:
            raise ConfigError(f"invalid approved_gate for {milestone_id}")
    gates = ledger["approved_gates"]
    if not isinstance(gates, dict):
        raise ConfigError("status ledger approved_gates must be an object")
    for gate_name in ("engineering", "scientific", "rights"):
        if gate_name not in gates:
            raise ConfigError(f"status ledger missing approved_gates.{gate_name}")
        if not isinstance(gates[gate_name], dict):
            raise ConfigError(f"approved_gates.{gate_name} must be an object")
        if gates[gate_name].get("status") not in {"PENDING", "APPROVED", "REJECTED", "BLOCKED"}:
            raise ConfigError(f"invalid status for approved_gates.{gate_name}")
    return copy.deepcopy(ledger)


def load_status_ledger(path: str | Path) -> dict[str, Any]:
    ledger_path = Path(path)
    try:
        text = ledger_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read status ledger {ledger_path}: {exc}") from exc
    return validate_status_ledger(parse_json_strict(text))


def update_milestone_status(
    ledger: dict[str, Any],
    milestone_id: str,
    status: str,
    *,
    approved_gate: str = PENDING_GATE,
    evidence: list[str] | None = None,
) -> dict[str, Any]:
    """Return an updated copy; approval flags cannot be self-granted here."""

    if status not in VALID_STATUSES:
        raise ConfigError(f"invalid status: {status!r}")
    if approved_gate not in VALID_APPROVED_GATES:
        raise ConfigError(f"invalid approved_gate: {approved_gate!r}")
    updated = copy.deepcopy(validate_status_ledger(ledger))
    milestones = updated["milestones"]
    if milestone_id not in milestones:
        raise ConfigError(f"unknown milestone: {milestone_id}")
    entry = milestones[milestone_id]
    entry["status"] = status
    entry["approved_gate"] = approved_gate
    if evidence is not None:
        entry["evidence"] = list(evidence)
    return validate_status_ledger(updated)


def require_gate_approved(ledger: dict[str, Any], milestone_id: str, gate: str) -> None:
    """Fail closed unless this milestone and the requested gate are both approved."""

    if gate not in APPROVED_GATE_VALUES:
        raise GateError(f"unknown gate: {gate}")
    validated = validate_status_ledger(ledger)
    gates = validated["approved_gates"]
    if gate not in gates or gates[gate].get("status") != "APPROVED":
        raise GateError(f"{gate} gate is not approved for {milestone_id}")
    milestone = validated["milestones"].get(milestone_id)
    if milestone is None:
        raise GateError(f"unknown milestone: {milestone_id}")
    milestone_approved_gate = milestone.get("approved_gate")
    if milestone_approved_gate not in APPROVED_GATE_VALUES[gate]:
        raise GateError(
            f"{milestone_id} approved_gate={milestone_approved_gate!r} does not approve "
            f"the {gate} gate"
        )
    if milestone.get("status") not in GATE_STATUS_REQUIREMENTS[gate]:
        raise GateError(
            f"{milestone_id} status={milestone.get('status')!r} does not allow "
            f"gate-protected work for {gate}"
        )


def write_status_ledger(path: str | Path, ledger: dict[str, Any]) -> str:
    validated = validate_status_ledger(ledger)
    return atomic_write_json(Path(path), validated, canonical=False)
