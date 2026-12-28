"""Append-only local trial ledger with duplicate detection and hard cap (M07)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from ..exceptions import BudgetError, ConfigError
from ..provenance import atomic_write_json, canonical_json_sha256


def ledger_path(config: Any) -> Path:
    return Path(config.artifact_dir) / "research" / "trial_ledger.json"


def load_trial_ledger(path: str | Path) -> dict[str, Any]:
    ledger_file = Path(path)
    if not ledger_file.is_file():
        return {
            "schema_version": "1.0",
            "append_only": True,
            "entries": [],
            "entry_count": 0,
        }
    payload = json.loads(ledger_file.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ConfigError("invalid trial ledger structure")
    if payload.get("entry_count") != len(payload["entries"]):
        raise ConfigError("trial ledger entry_count mismatch")
    return payload


def record_trial(
    path: str | Path,
    entry: dict[str, Any],
    *,
    trial_cap: int = 12,
) -> dict[str, Any]:
    if trial_cap < 1:
        raise ConfigError("trial_cap must be positive")
    ledger_file = Path(path)
    ledger = load_trial_ledger(ledger_file)
    entries = ledger["entries"]
    trial_id = str(entry.get("trial_id") or "")
    if not trial_id:
        trial_id = canonical_json_sha256(entry)
        entry = {**entry, "trial_id": trial_id}
    for existing in entries:
        if str(existing.get("trial_id")) == trial_id:
            return {
                "duplicate": True,
                "entry": existing,
                "entry_count": int(ledger["entry_count"]),
                "ledger_path": str(ledger_file),
            }
    if len(entries) >= int(trial_cap):
        raise BudgetError(
            f"trial cap {trial_cap} reached; new attempts require preregistered revision"
        )
    record = {
        **entry,
        "sequence": len(entries) + 1,
        "trial_id": trial_id,
    }
    updated = {
        "schema_version": "1.0",
        "append_only": True,
        "entries": [*entries, record],
        "entry_count": len(entries) + 1,
    }
    atomic_write_json(ledger_file, updated, canonical=True)
    return {
        "duplicate": False,
        "entry": record,
        "entry_count": int(cast(int, updated["entry_count"])),
        "ledger_path": str(ledger_file),
    }


__all__ = ["ledger_path", "load_trial_ledger", "record_trial"]
