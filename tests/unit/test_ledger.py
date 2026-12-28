from __future__ import annotations

import copy
from pathlib import Path

import pytest

from mjepa.exceptions import ConfigError, GateError
from mjepa.ledger import (
    VALID_STATUSES,
    load_status_ledger,
    require_gate_approved,
    update_milestone_status,
    validate_status_ledger,
    write_status_ledger,
)
from tests.conftest import REPO_ROOT


def test_research_status_ledger_is_valid() -> None:
    ledger = load_status_ledger(REPO_ROOT / "research" / "status.json")
    assert ledger["branch"]
    assert set(ledger["milestones"]) == {f"M{i:02d}" for i in range(16)}
    assert ledger["approved_gates"]["engineering"]["status"] == "APPROVED"
    assert ledger["approved_gates"]["scientific"]["status"] == "PENDING"
    assert ledger["approved_gates"]["rights"]["status"] == "PENDING"
    for entry in ledger["milestones"].values():
        assert entry["status"] in VALID_STATUSES
    require_gate_approved(ledger, "M00", "engineering")
    require_gate_approved(ledger, "M01", "engineering")
    require_gate_approved(ledger, "M02", "engineering")
    require_gate_approved(ledger, "M03", "engineering")
    with pytest.raises(GateError, match="approved_gate"):
        require_gate_approved(ledger, "M04", "engineering")
    with pytest.raises(GateError, match="scientific gate is not approved"):
        require_gate_approved(ledger, "M00", "scientific")


def test_ledger_update_round_trip(tmp_path: Path) -> None:
    ledger = load_status_ledger(REPO_ROOT / "research" / "status.json")
    previous_status = ledger["milestones"]["M00"]["status"]
    updated = update_milestone_status(
        ledger,
        "M00",
        "IN_PROGRESS",
        approved_gate="PENDING",
        evidence=["tests"],
    )
    assert updated["milestones"]["M00"]["status"] == "IN_PROGRESS"
    assert ledger["milestones"]["M00"]["status"] == previous_status
    path = tmp_path / "status.json"
    write_status_ledger(path, updated)
    loaded = load_status_ledger(path)
    assert loaded["milestones"]["M00"]["evidence"] == ["tests"]

    with pytest.raises(ConfigError):
        update_milestone_status(ledger, "M99", "PLANNED")
    with pytest.raises(ConfigError):
        update_milestone_status(ledger, "M00", "NOT_A_STATUS")
    with pytest.raises(ConfigError):
        update_milestone_status(ledger, "M00", "PLANNED", approved_gate="INVALID")
    broken = copy.deepcopy(ledger)
    broken["milestones"]["M00"]["status"] = "UNKNOWN"
    with pytest.raises(ConfigError):
        validate_status_ledger(broken)
    broken = copy.deepcopy(ledger)
    broken["unexpected"] = 1
    with pytest.raises(ConfigError):
        validate_status_ledger(broken)


def test_require_gate_approved_checks_milestone_specific_approval() -> None:
    ledger = load_status_ledger(REPO_ROOT / "research" / "status.json")

    # A global engineering approval must not unlock a milestone whose own gate is pending.
    global_only = copy.deepcopy(ledger)
    global_only["approved_gates"]["engineering"]["status"] = "APPROVED"
    global_only["milestones"]["M00"]["approved_gate"] = "PENDING"
    global_only["milestones"]["M01"]["approved_gate"] = "PENDING"
    with pytest.raises(GateError, match="approved_gate"):
        require_gate_approved(global_only, "M00", "engineering")
    with pytest.raises(GateError, match="approved_gate"):
        require_gate_approved(global_only, "M01", "engineering")

    # Even if M01 is marked ENGINEERING_PASS, its own approved_gate must be approved.
    pending_m01 = copy.deepcopy(global_only)
    pending_m01["milestones"]["M01"]["status"] = "ENGINEERING_PASS"
    pending_m01["milestones"]["M01"]["approved_gate"] = "PENDING"
    with pytest.raises(GateError, match="approved_gate"):
        require_gate_approved(pending_m01, "M01", "engineering")

    approved_m00 = copy.deepcopy(global_only)
    approved_m00["milestones"]["M00"]["approved_gate"] = "ENGINEERING_PASS"
    require_gate_approved(approved_m00, "M00", "engineering")
    with pytest.raises(GateError, match="scientific gate is not approved"):
        require_gate_approved(approved_m00, "M00", "scientific")
    with pytest.raises(GateError, match="scientific gate is not approved"):
        require_gate_approved(ledger, "M00", "scientific")

    wrong_milestone_gate = copy.deepcopy(approved_m00)
    wrong_milestone_gate["approved_gates"]["scientific"]["status"] = "APPROVED"
    with pytest.raises(GateError, match="does not approve"):
        require_gate_approved(wrong_milestone_gate, "M00", "scientific")

    scientific = copy.deepcopy(approved_m00)
    scientific["approved_gates"]["scientific"]["status"] = "APPROVED"
    scientific["milestones"]["M00"]["status"] = "SCIENTIFIC_PASS"
    scientific["milestones"]["M00"]["approved_gate"] = "SCIENTIFIC_PASS"
    require_gate_approved(scientific, "M00", "scientific")
    with pytest.raises(GateError, match="does not approve"):
        require_gate_approved(scientific, "M00", "engineering")
    with pytest.raises(GateError, match="unknown gate"):
        require_gate_approved(scientific, "M00", "unknown")
