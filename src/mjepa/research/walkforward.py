"""Synthetic-only walk-forward rehearsal report with fail-closed rights status (M07)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ..config import config_raw
from ..exceptions import ConfigError, GateError
from ..provenance import atomic_write_json, canonical_json_sha256, sha256_file
from ..types import OPERATOR_RIGHTS_SCOPE, LoadedConfig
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
    del config
    return "NOT_ENFORCED"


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


def _load_real_fold_report(
    config: LoadedConfig, fold_id: str
) -> dict[str, Any]:
    path = config.artifact_dir / "real_research" / f"{fold_id}_evaluation.json"
    if not path.is_file():
        return {
            "fold": fold_id,
            "status": "NOT_MATERIALIZED",
            "reason": "real restricted fold evaluation artifact missing",
            "scientific_pass": False,
            "artifact_path": str(path),
            "artifact_exists": False,
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ConfigError(f"real fold report must be an object: {path}")
    if payload.get("config_sha256") != config.sha256:
        raise ConfigError(
            f"real fold report config_sha256 mismatch: {path}; regenerate evaluation"
        )
    hashable = {
        key: value
        for key, value in payload.items()
        if key not in {"report_hash", "report_path"}
    }
    if payload.get("report_hash") != canonical_json_sha256(hashable):
        raise ConfigError(f"real fold report hash mismatch: {path}")
    return {
        "fold": fold_id,
        "status": str(payload.get("status", "UNKNOWN")),
        "gate_status": payload.get("gate_status"),
        "scientific_pass": bool(payload.get("scientific_pass", False)),
        "sufficient_sample": bool(payload.get("sufficient_sample", False)),
        "evaluation_day_count": payload.get("evaluation_day_count"),
        "min_eval_sessions": payload.get("min_eval_sessions"),
        "row_counts": payload.get("row_counts"),
        "split_sha256": payload.get("split_sha256"),
        "embargo_sessions": payload.get("embargo_sessions"),
        "h1_quotes_iv_increment": payload.get("h1_quotes_iv_increment"),
        "h2_greek_increment": payload.get("h2_greek_increment"),
        "full_vs_price_only": payload.get("full_vs_price_only"),
        "gbr_h1_quotes_iv_increment": payload.get("gbr_h1_quotes_iv_increment"),
        "gbr_h2_greek_increment": payload.get("gbr_h2_greek_increment"),
        "gbr_full_vs_price_only": payload.get("gbr_full_vs_price_only"),
        "multiple_comparisons": payload.get("multiple_comparisons"),
        "calibration_primary": payload.get("calibration_primary"),
        "uncalibrated_models": payload.get("uncalibrated_models"),
        "b1_persistence_beats_b2_full": payload.get(
            "b1_persistence_beats_b2_full"
        ),
        "b1_ewma_beats_b2_full": payload.get("b1_ewma_beats_b2_full"),
        "b1_persistence_beats_b2_gbr_full": payload.get(
            "b1_persistence_beats_b2_gbr_full"
        ),
        "b1_ewma_beats_b2_gbr_full": payload.get(
            "b1_ewma_beats_b2_gbr_full"
        ),
        "restricted_data_study": bool(payload.get("restricted_data_study", False)),
        "code_revision": payload.get("code_revision"),
        "generated_at_utc": payload.get("generated_at_utc"),
        "environment": payload.get("environment"),
        "report_hash": payload.get("report_hash"),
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
    if not synthetic:
        fold_reports = [
            _load_real_fold_report(config, fold_id) for fold_id in fold_list
        ]
        all_materialized = all(item["artifact_exists"] for item in fold_reports)
        all_sufficient = all(
            item.get("status") == "EVALUATED" for item in fold_reports
        )
        min_positive = int(evaluation.get("min_positive_dev_folds", 2))
        positive_folds = sum(
            1
            for item in fold_reports
            if bool(
                (item.get("h1_quotes_iv_increment") or {}).get(
                    "passes_primary_gate", False
                )
            )
        )
        dev_gate_met = bool(all_sufficient and positive_folds >= min_positive)
        if not all_materialized:
            status, gate_status = "BLOCKED", "REAL_DEV_REHEARSAL_INCOMPLETE"
        elif not all_sufficient:
            status, gate_status = "INCONCLUSIVE", "INCONCLUSIVE_INSUFFICIENT_DAYS"
        elif dev_gate_met:
            status = "DEV_GATE_MET_PENDING_REVIEW"
            gate_status = status
        else:
            status, gate_status = "DEV_GATE_NOT_MET", "DEV_GATE_NOT_MET"
        out_dir = config.artifact_dir / "research"
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "walkforward_real.json"
        first_meta = next(
            (item for item in fold_reports if item.get("artifact_exists")), {}
        )
        report: dict[str, Any] = {
            "schema_version": "1.0",
            "stage": "real_restricted_development",
            "fold_list": fold_list,
            "fold_reports": fold_reports,
            "rights_status": rights_status,
            "rights_scope_id": OPERATOR_RIGHTS_SCOPE,
            "config_sha256": config.sha256,
            "code_revision": first_meta.get("code_revision"),
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "environment": first_meta.get("environment"),
            "synthetic": False,
            "restricted_data_study": True,
            "positive_dev_folds": positive_folds,
            "min_positive_dev_folds": min_positive,
            "dev_gate_met": dev_gate_met,
            "status": status,
            "gate_status": gate_status,
            "scientific_pass": False,
            "real_data_blocked": False,
            "all_folds_materialized": all_materialized,
            "all_folds_sufficient": all_sufficient,
            "notes": [
                "restricted study on option-Greek underlying_price observations, not OHLCV",
                "no sealed F lookup; F remains locked",
                "G0/G1/G2 scientific claims require independent review and canonical data gaps",
                "negative or non-significant dev results are reported honestly",
            ],
        }
        report_hash = canonical_json_sha256(report)
        report["report_hash"] = report_hash
        atomic_write_json(report_path, report, canonical=True)
        trial = record_trial(
            ledger_path(config),
            {
                "stage": "real_restricted_development",
                "fold_list": fold_list,
                "config_sha256": config.sha256,
                "status": status,
                "report_hash": report_hash,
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
    fold_reports = [_load_fold_report(config, fold_id) for fold_id in fold_list]
    all_materialized = all(item["artifact_exists"] for item in fold_reports)
    all_sufficient = all(
        item.get("status") == "EVALUATED" for item in fold_reports
    )
    if not all_materialized:
        status = "BLOCKED"
        gate_status = "SYNTHETIC_REHEARSAL_INCOMPLETE"
    elif not all_sufficient:
        status = "INCONCLUSIVE"
        gate_status = "INCONCLUSIVE_INSUFFICIENT_DAYS"
    else:
        status = "DEV_INCONCLUSIVE_PENDING_REVIEW"
        gate_status = "DEV_INCONCLUSIVE_PENDING_REVIEW"
    out_dir = config.artifact_dir / "research"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "walkforward_synthetic.json"
    synthetic_report: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "synthetic_rehearsal",
        "fold_list": fold_list,
        "fold_reports": fold_reports,
        "rights_status": rights_status,
        "rights_scope_id": "synthetic-local",
        "config_sha256": config.sha256,
        "synthetic": True,
        "status": status,
        "gate_status": gate_status,
        "scientific_pass": False,
        "real_data_blocked": False,
        "all_folds_materialized": all_materialized,
        "all_folds_sufficient": all_sufficient,
        "notes": [
            "no real data, no live/provider calls, no sealed F lookup",
            "real-data scientific result remains BLOCKED until G0 rights/quality",
            "missing synthetic folds are reported explicitly, not fabricated",
            "no candidate/champion selection or F unlock in this rehearsal",
        ],
    }
    report_hash = canonical_json_sha256(synthetic_report)
    synthetic_report["report_hash"] = report_hash
    atomic_write_json(report_path, synthetic_report, canonical=True)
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
        **synthetic_report,
        "report_path": str(report_path),
        "trial_ledger": trial,
    }


__all__ = ["run_synthetic_walkforward"]
