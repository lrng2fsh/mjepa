"""Sealed-holdout guard helpers (M07)."""

from __future__ import annotations

from typing import Any

from ..config import config_raw
from ..exceptions import GateError
from ..types import LoadedConfig


def require_holdout_guard(
    config: LoadedConfig, fold_id: str | None = None
) -> dict[str, Any]:
    raw = config_raw(config)
    evaluation = raw.get("evaluation")
    if not isinstance(evaluation, dict):
        raise GateError("config.evaluation is missing; sealed holdout guard cannot be evaluated")
    sealed = str(evaluation.get("sealed_holdout", "F"))
    unlocked = bool(evaluation.get("holdout_unlocked", False))
    target = str(fold_id) if fold_id is not None else sealed
    if target == sealed and not unlocked:
        raise GateError(
            f"fold {sealed} is sealed and holdout_unlocked is false; "
            "explicit operator unlock is required"
        )
    return {
        "fold": target,
        "sealed_holdout": sealed,
        "holdout_unlocked": unlocked,
        "allowed": True,
        "note": "unlock is controlled by operator-approved config; no auto-unlock path",
    }


__all__ = ["require_holdout_guard"]
