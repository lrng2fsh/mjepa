"""Guarded mock/paper shadow replay, monitoring and safe stop (M14)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .config import config_raw
from .evaluation.forecast_contract import validate_forecast_record
from .exceptions import ConfigError, GateError, RightsError
from .features.labels import labels_dir
from .provenance import atomic_write_json
from .types import LoadedConfig

SHADOW_SCHEMA_VERSION = "1.0"
DEFAULT_MIN_SHADOW_SESSIONS = 30


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _state_path(config: LoadedConfig, state_dir: str | Path | None = None) -> Path:
    base = Path(state_dir) if state_dir is not None else config.artifact_dir / "shadow"
    return base / "state.json"


def load_shadow_state(
    config: LoadedConfig, *, state_dir: str | Path | None = None
) -> dict[str, Any]:
    path = _state_path(config, state_dir)
    if not path.is_file():
        return {
            "schema_version": SHADOW_SCHEMA_VERSION,
            "process_state": "STOPPED",
            "orders_enabled": False,
            "live_service_enabled": False,
            "forecasts": {},
            "scores": {},
            "sessions": [],
            "warnings": [],
            "events": [],
            "model_version": None,
            "last_replay": None,
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"shadow state unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError("shadow state must be an object")
    return payload


def _save_shadow_state(
    config: LoadedConfig,
    state: Mapping[str, Any],
    *,
    state_dir: str | Path | None = None,
) -> Path:
    path = _state_path(config, state_dir)
    atomic_write_json(path, dict(state), canonical=True)
    return path


def shadow_status(
    config: LoadedConfig, *, state_dir: str | Path | None = None
) -> dict[str, Any]:
    state = load_shadow_state(config, state_dir=state_dir)
    return {
        "schema_version": SHADOW_SCHEMA_VERSION,
        "status": "ok",
        "process_state": state.get("process_state", "STOPPED"),
        "orders_enabled": False,
        "live_service_enabled": False,
        "forecast_count": len(state.get("forecasts", {})),
        "score_count": len(state.get("scores", {})),
        "session_count": len(state.get("sessions", [])),
        "model_version": state.get("model_version"),
        "warnings": list(state.get("warnings", [])),
        "last_replay": state.get("last_replay"),
        "state_path": str(_state_path(config, state_dir)),
        "no_broker_or_order_api": True,
    }


def _shadow_forecast_from_prediction(
    row: Mapping[str, Any],
) -> dict[str, Any]:
    decision_ts = row.get("decision_ts")
    if not isinstance(decision_ts, datetime):
        raise ConfigError("shadow prediction row missing decision_ts")
    as_of = decision_ts.astimezone(UTC).isoformat().replace("+00:00", "Z")
    created = decision_ts.astimezone(UTC).isoformat().replace("+00:00", "Z")
    import math

    def finite(value: Any, field: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"shadow prediction {field} missing")
        number = float(value)
        if not math.isfinite(number):
            raise ConfigError(f"shadow prediction {field} non-finite")
        return number

    q10, q50, q90 = (
        finite(row["q10"], "q10"),
        finite(row["q50"], "q50"),
        finite(row["q90"], "q90"),
    )
    rq10, rq50, rq90 = (
        finite(row["r_q10"], "r_q10"),
        finite(row["r_q50"], "r_q50"),
        finite(row["r_q90"], "r_q90"),
    )
    forecast = {
        "schema_version": "1.0",
        "forecast_id": str(row.get("forecast_id") or f"shadow:{row['asset_id']}:{as_of}"),
        "model_id": str(row.get("model_id") or "B0"),
        "feature_version": "surface-v1",
        "asset_id": str(row["asset_id"]),
        "as_of": as_of,
        "created_at": created,
        "horizon_steps": int(row["horizon_steps"]),
        "interval_minutes": 5,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "coverage": 0.8,
        "abstain": False,
        "reason_codes": [],
        "calibration_status": str(row.get("calibration_status", "uncalibrated")),
        "log_rv_quantiles": {"q10": q10, "q50": q50, "q90": q90},
        "return_quantiles": {"q10": rq10, "q50": rq50, "q90": rq90},
        "transition_probabilities": None,
    }
    if forecast["calibration_status"] not in {
        "calibrated",
        "uncalibrated",
        "not_applicable",
    }:
        forecast["calibration_status"] = "uncalibrated"
    return validate_forecast_record(forecast)


def _pinball(target: float, prediction: float, tau: float) -> float:
    error = target - prediction
    return float(max(tau * error, (tau - 1.0) * error))


def monitor_events(
    *,
    sessions_completed: int,
    coverage: float | None,
    ood_fraction: float = 0.0,
    abstain_fraction: float = 0.0,
    rights_ok: bool = True,
    data_gaps: int = 0,
    stale_snapshots: int = 0,
    model_version_ok: bool = True,
    min_sessions: int = DEFAULT_MIN_SHADOW_SESSIONS,
) -> dict[str, Any]:
    warnings: list[str] = []
    stops: list[str] = []
    if not rights_ok:
        stops.append("rights_cancelled")
    if stale_snapshots > 0:
        stops.append("stale_snapshot")
    if not model_version_ok:
        stops.append("model_version_mismatch_or_rollback")
    if data_gaps > 0:
        warnings.append("data_gaps_observed")
    if data_gaps > 2:
        stops.append("sustained_data_gap")
    if ood_fraction > 0.10:
        warnings.append("ood_fraction_above_0.10")
    if abstain_fraction > 0.10:
        warnings.append("abstain_fraction_above_0.10")
    if coverage is not None and sessions_completed >= 20 and not (
        0.70 <= coverage <= 0.90
    ):
        warnings.append("coverage_outside_0.70_0.90")
    if sessions_completed < min_sessions:
        warnings.append("insufficient_shadow_sessions")
    if stops:
        action = "STOP"
    elif warnings:
        action = "WARN"
    else:
        action = "OK"
    return {
        "action": action,
        "warnings": warnings,
        "stops": stops,
        "paper_requirement_met": bool(
            sessions_completed >= min_sessions and not stops and action != "WARN"
        ),
        "sessions_completed": int(sessions_completed),
        "min_sessions": int(min_sessions),
        "coverage": coverage,
        "ood_fraction": float(ood_fraction),
        "abstain_fraction": float(abstain_fraction),
        "data_gaps": int(data_gaps),
        "stale_snapshots": int(stale_snapshots),
    }


def run_shadow_replay(
    config: LoadedConfig,
    *,
    synthetic: bool = True,
    state_dir: str | Path | None = None,
    min_sessions: int = DEFAULT_MIN_SHADOW_SESSIONS,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError(
            "real shadow replay requires authorized current observations, rights and operator start"
        )
    raw = config_raw(config)
    if raw["mode"] != "synthetic":
        raise RightsError("shadow replay real-data path is blocked")
    state = load_shadow_state(config, state_dir=state_dir)
    state.setdefault("forecasts", {})
    state.setdefault("scores", {})
    state.setdefault("sessions", [])
    state.setdefault("warnings", [])
    state.setdefault("events", [])
    prediction_path = (
        config.artifact_dir
        / "_shadow_input"
    )
    # Use existing D1 synthetic baseline predictions and labels.
    pred_file = (
        config.artifact_dir
        / "D1_baseline_synthetic"
        / "models"
        / "B0"
        / "all"
        / "predictions.parquet"
    )
    if not pred_file.is_file():
        raise ConfigError(f"shadow mock replay predictions missing: {pred_file}")
    label_file = labels_dir(config, "D1", synthetic=True) / "labels.parquet"
    if not label_file.is_file():
        raise ConfigError(f"shadow mock replay labels missing: {label_file}")
    del prediction_path
    pred_rows = [
        dict(row)
        for row in pq.read_table(pred_file).to_pylist()
        if str(row.get("role")) == "evaluation"
    ]
    label_rows = [dict(row) for row in pq.read_table(label_file).to_pylist()]
    labels: dict[tuple[str, datetime, int], dict[str, Any]] = {}
    for row in label_rows:
        ts = row.get("decision_ts")
        if isinstance(ts, datetime):
            labels[(str(row["asset_id"]), ts.astimezone(UTC), int(row["horizon_steps"]))] = row
    # Collect forecast and maturity events; process final chronological order.
    events: list[tuple[datetime, int, tuple[str, datetime, int]]] = []
    forecast_by_key: dict[tuple[str, datetime, int], dict[str, Any]] = {}
    for row in pred_rows:
        decision_ts = row.get("decision_ts")
        if not isinstance(decision_ts, datetime):
            continue
        key = (str(row["asset_id"]), decision_ts.astimezone(UTC), int(row["horizon_steps"]))
        forecast = _shadow_forecast_from_prediction(row)
        forecast_by_key[key] = forecast
        events.append((decision_ts.astimezone(UTC), 0, key))
        label = labels.get(key)
        available = label.get("label_available_ts") if label is not None else None
        if (
            label is not None
            and bool(label.get("valid"))
            and isinstance(available, datetime)
            and available.astimezone(UTC) >= decision_ts.astimezone(UTC)
        ):
            events.append((available.astimezone(UTC), 1, key))
    events.sort(key=lambda item: (item[0], item[1], item[2][0], item[2][1], item[2][2]))
    new_forecasts = 0
    new_scores = 0
    for event_ts, kind, key in events:
        asset_id, decision_ts, horizon = key
        forecast = forecast_by_key[key]
        forecast_id = str(forecast["forecast_id"])
        if kind == 0:
            existing = state["forecasts"].get(forecast_id)
            if existing is not None and existing != forecast:
                raise ConfigError("immutable shadow forecast cannot be retroactively changed")
            if existing is None:
                state["forecasts"][forecast_id] = forecast
                state["events"].append(
                    {
                        "type": "FORECAST",
                        "ts": event_ts.isoformat(),
                        "forecast_id": forecast_id,
                    }
                )
                new_forecasts += 1
        else:
            if forecast_id in state["scores"]:
                continue
            label = labels[key]
            y_true = float(label["Y_H"])
            quantiles = forecast["log_rv_quantiles"]
            assert isinstance(quantiles, Mapping)
            score = {
                "forecast_id": forecast_id,
                "asset_id": asset_id,
                "session_date": event_ts.date().isoformat(),
                "scored_at": _now(),
                "actual_available_ts": event_ts.isoformat(),
                "Y_H": y_true,
                "pinball_mean": float(
                    sum(
                        _pinball(y_true, float(quantiles[q]), tau)
                        for tau, q in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90"))
                    )
                    / 3.0
                ),
                "covered": bool(
                    float(quantiles["q10"]) <= y_true <= float(quantiles["q90"])
                ),
            }
            state["scores"][forecast_id] = score
            state["events"].append(
                {
                    "type": "SCORE",
                    "ts": event_ts.isoformat(),
                    "forecast_id": forecast_id,
                    "actual_available_ts": event_ts.isoformat(),
                }
            )
            new_scores += 1
    sessions = sorted(
        {
            str(forecast["as_of"])[:10]
            for forecast in state["forecasts"].values()
            if isinstance(forecast, Mapping)
        }
    )
    state["sessions"] = sessions
    scores = list(state["scores"].values())
    coverage = (
        float(sum(1 for score in scores if bool(score["covered"])) / len(scores))
        if scores
        else None
    )
    monitoring = monitor_events(
        sessions_completed=len(sessions),
        coverage=coverage,
        ood_fraction=0.0,
        abstain_fraction=0.0,
        rights_ok=True,
        data_gaps=0,
        stale_snapshots=0,
        model_version_ok=True,
        min_sessions=min_sessions,
    )
    state["process_state"] = "STOPPED"
    state["orders_enabled"] = False
    state["live_service_enabled"] = False
    state["warnings"] = list(monitoring["warnings"])
    state["model_version"] = "B0:all"
    replay_manifest = {
        "schema_version": SHADOW_SCHEMA_VERSION,
        "status": "MOCK_REPLAY_COMPLETE"
        if monitoring["paper_requirement_met"]
        else "INSUFFICIENT_SESSIONS_OR_WARNINGS",
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "scientific_pass": False,
        "g4_attempted": False,
        "process_state": "STOPPED",
        "orders_enabled": False,
        "new_forecasts": new_forecasts,
        "new_scores": new_scores,
        "forecast_count": len(state["forecasts"]),
        "score_count": len(state["scores"]),
        "sessions": len(sessions),
        "coverage": coverage,
        "mean_pinball": (
            float(sum(float(score["pinball_mean"]) for score in scores) / len(scores))
            if scores
            else None
        ),
        "monitoring": monitoring,
        "model_version": state["model_version"],
        "state_path": str(_save_shadow_state(config, state, state_dir=state_dir)),
        "events_processed": len(events),
        "idempotent_replay": True,
        "notes": [
            "mock replay only; local service starts/stays STOPPED",
            "forecasts immutable as-of; scores appended only at actual availability",
            "no orders, broker call, live service or automatic retraining",
        ],
        "run_hash": hashlib.sha256(
            json.dumps(
                {
                    "forecasts": len(state["forecasts"]),
                    "scores": len(state["scores"]),
                    "sessions": sessions,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
    }
    state["last_replay"] = replay_manifest
    _save_shadow_state(config, state, state_dir=state_dir)
    return replay_manifest


def stop_shadow_process(
    config: LoadedConfig,
    *,
    reason: str,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    state = load_shadow_state(config, state_dir=state_dir)
    state["process_state"] = "STOPPED"
    state["orders_enabled"] = False
    state["live_service_enabled"] = False
    warnings = list(state.get("warnings", []))
    if reason not in warnings:
        warnings.append(reason)
    state["warnings"] = warnings
    state.setdefault("events", []).append(
        {"type": "STOP", "ts": _now(), "reason": reason}
    )
    _save_shadow_state(config, state, state_dir=state_dir)
    return {"status": "stopped", "reason": reason, "process_state": "STOPPED"}


def require_shadow_start_authorization(
    config: LoadedConfig, *, explicit_operator_start: bool = False
) -> None:
    if not explicit_operator_start:
        raise GateError("shadow process starts STOPPED; explicit operator start required")
    raw = config_raw(config)
    if not bool(raw["limits"].get("allow_real_data", False)):
        raise RightsError("real shadow requires approved rights and G0")
    raise GateError("live shadow start is not implemented in M14 mock-only scope")


__all__ = [
    "DEFAULT_MIN_SHADOW_SESSIONS",
    "SHADOW_SCHEMA_VERSION",
    "load_shadow_state",
    "monitor_events",
    "require_shadow_start_authorization",
    "run_shadow_replay",
    "shadow_status",
    "stop_shadow_process",
]
