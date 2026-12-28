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
    assert ledger["approved_gates"]["engineering"]["status"] == "PENDING"
    assert ledger["approved_gates"]["scientific"]["status"] == "PENDING"
    assert ledger["approved_gates"]["rights"]["status"] == "PENDING"
    for entry in ledger["milestones"].values():
        assert entry["status"] in VALID_STATUSES
    with pytest.raises(GateError):
        require_gate_approved(ledger, "M00", "engineering")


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
    broken = copy.deepcopy(ledger)
    broken["milestones"]["M00"]["status"] = "UNKNOWN"
    with pytest.raises(ConfigError):
        validate_status_ledger(broken)
    broken = copy.deepcopy(ledger)
    broken["unexpected"] = 1
    with pytest.raises(ConfigError):
        validate_status_ledger(broken)
