"""Synthetic-only walk-forward rehearsal report with fail-closed rights status (M07)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ..config import config_raw
from ..exceptions import ConfigError, GateError, RightsError
from ..provenance import atomic_write_json, canonical_json_sha256, sha256_file
from ..types import LoadedConfig
from .holdout import require_holdout_guard
from .trials import ledger_path, record_trial


def _parse_folds(folds: Sequence[str] | str) -> list[str]:
    if isinstance(folds, str):
        values = [item.strip() for item in folds.split(",") if item.strip()]
    else:
        values = [str(item).strip() for item in folds if str(item).strip()]
    if not values:
        raise ConfigError("at least one fold is required")
    return sorted(set(values))


def _rights_status(config: LoadedConfig) -> str:
    rights_path = config.root / "configs" / "data_rights.json"
    if rights_path.is_file():
        payload = json.loads(rights_path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            return str(payload.get("status", "BLOCKED_REAL_DATA"))
    return "BLOCKED_REAL_DATA"


def _load_fold_report(
    config: LoadedConfig, fold_id: str
) -> dict[str, Any]:
    path = config.artifact_dir / f"{fold_id}_baseline_synthetic" / "evaluation.json"
    if not path.is_file():
        return {
            "fold": fold_id,
            "status": "NOT_MATERIALIZED",
            "reason": "synthetic baseline evaluation artifact missing; fold not built",
            "scientific_pass": False,
            "artifact_path": str(path),
            "artifact_exists": False,
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = []
    for item in payload.get("metrics", []):
        if not isinstance(item, Mapping):
            continue
        metrics.append(
            {
                "key": item.get("key"),
                "model_id": item.get("model_id"),
                "variant": item.get("variant"),
                "loss": item.get("loss"),
                "day_count": item.get("day_count"),
                "evaluation_rows": item.get("evaluation_rows"),
                "coverage_q10_q90": item.get("coverage_q10_q90"),
                "calibration_status": item.get("calibration_status"),
            }
        )
    return {
        "fold": fold_id,
        "status": str(payload.get("status", "UNKNOWN")),
        "gate_status": payload.get("gate_status"),
        "scientific_pass": bool(payload.get("scientific_pass", False)),
        "reason": payload.get("insufficient_sample_reason"),
        "reference_comparison": payload.get("reference_comparison"),
        "metric_count": len(metrics),
        "metrics": metrics,
        "comparisons": payload.get("comparisons", []),
        "artifact_path": str(path),
        "artifact_exists": True,
        "artifact_sha256": sha256_file(path),
    }


def run_synthetic_walkforward(
    config: LoadedConfig,
    *,
    folds: Sequence[str] | str = ("D1", "D2", "D3"),
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError(
            "real-data walk-forward requires written rights, G0 quality and operator approval"
        )
    fold_list = _parse_folds(folds)
    raw = config_raw(config)
    evaluation = raw["evaluation"]
    assert isinstance(evaluation, Mapping)
    sealed = str(evaluation.get("sealed_holdout", "F"))
    if sealed in fold_list:
        require_holdout_guard(config, sealed)
        raise GateError("sealed holdout cannot be selected by default walk-forward")
    for fold_id in fold_list:
        if fold_id == sealed:
            require_holdout_guard(config, fold_id)
    rights_status = _rights_status(config)
    fold_reports = [_load_fold_report(config, fold_id) for fold_id in fold_list]
    all_materialized = all(item["artifact_exists"] for item in fold_reports)
    all_sufficient = all(
        item.get("status") == "EVALUATED" for item in fold_reports
    )
    if rights_status == "BLOCKED_REAL_DATA":
        status = "BLOCKED"
        gate_status = "BLOCKED_G0_RIGHTS"
    elif not all_materialized:
        status = "BLOCKED"
        gate_status = "SYNTHETIC_REHEARSAL_INCOMPLETE"
    elif not all_sufficient:
        status = "INCONCLUSIVE"
        gate_status = "INCONCLUSIVE_INSUFFICIENT_DAYS"
    else:
        status = "DEV_INCONCLUSIVE_PENDING_REVIEW"
        gate_status = "DEV_INCONCLUSIVE_PENDING_REVIEW"
    report_descriptor = {
        "schema_version": "1.0",
        "stage": "synthetic_rehearsal",
        "fold_list": fold_list,
        "fold_reports": fold_reports,
        "rights_status": rights_status,
        "config_sha256": config.sha256,
        "synthetic": True,
    }
    report_hash = canonical_json_sha256(report_descriptor)
    out_dir = config.artifact_dir / "research"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "walkforward_synthetic.json"
    report = {
        **report_descriptor,
        "status": status,
        "gate_status": gate_status,
        "scientific_pass": False,
        "real_data_blocked": rights_status == "BLOCKED_REAL_DATA",
        "all_folds_materialized": all_materialized,
        "all_folds_sufficient": all_sufficient,
        "report_hash": report_hash,
        "notes": [
            "no real data, no live/provider calls, no sealed F lookup",
            "real-data scientific result remains BLOCKED until G0 rights/quality",
            "missing synthetic folds are reported explicitly, not fabricated",
            "no candidate/champion selection or F unlock in this rehearsal",
        ],
    }
    atomic_write_json(report_path, report, canonical=True)
    trial = record_trial(
        ledger_path(config),
        {
            "stage": "synthetic_rehearsal",
            "fold_list": fold_list,
            "config_sha256": config.sha256,
            "status": status,
            "scientific_pass": False,
            "rights_status": rights_status,
            "artifact_path": str(report_path),
        },
        trial_cap=int(raw["train"]["core_trial_cap"]),
    )
    return {
        **report,
        "report_path": str(report_path),
        "trial_ledger": trial,
    }


__all__ = ["run_synthetic_walkforward"]
