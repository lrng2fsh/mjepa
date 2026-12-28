"""Forecast contract validator enforcing JSON schema and business semantics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from ..exceptions import ValidationError

ALLOWED_FIELDS = frozenset(
    {
        "schema_version",
        "forecast_id",
        "model_id",
        "feature_version",
        "asset_id",
        "as_of",
        "created_at",
        "horizon_steps",
        "interval_minutes",
        "synthetic",
        "rights_scope_id",
        "coverage",
        "abstain",
        "reason_codes",
        "calibration_status",
        "log_rv_quantiles",
        "return_quantiles",
        "iv_change_quantiles",
        "transition_probabilities",
        "transition_thresholds",
        "ood_score",
        "latent_state_id",
    }
)
REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "forecast_id",
        "model_id",
        "feature_version",
        "asset_id",
        "as_of",
        "created_at",
        "horizon_steps",
        "interval_minutes",
        "synthetic",
        "rights_scope_id",
        "coverage",
        "abstain",
        "reason_codes",
        "calibration_status",
        "log_rv_quantiles",
        "return_quantiles",
        "transition_probabilities",
    }
)
QUANTILE_KEYS = frozenset({"q10", "q50", "q90"})
PROBABILITY_KEYS = frozenset({"compression", "middle", "expansion"})


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(f"{field} must be finite")
    return number


def _parse_timestamp_utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field} must be a non-empty ISO datetime string")
    text = value.strip()
    if not (
        text.endswith("Z")
        or "+" in text[10:]
        or "-" in text[10:]
    ):
        raise ValidationError(f"{field} must include a timezone offset")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValidationError(f"invalid datetime in {field}: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ValidationError(f"{field} must include timezone information")
    return parsed.astimezone(UTC)


def _validate_quantiles(value: Any, field: str) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping) or set(value) != QUANTILE_KEYS:
        raise ValidationError(f"{field} must contain exactly q10, q50, q90")
    q10 = _finite_number(value["q10"], f"{field}.q10")
    q50 = _finite_number(value["q50"], f"{field}.q50")
    q90 = _finite_number(value["q90"], f"{field}.q90")
    if not (q10 <= q50 <= q90):
        raise ValidationError(f"{field} must satisfy q10 <= q50 <= q90")


def _reject_nonfinite_recursive(value: Any, path: str = "record") -> None:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{path} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _reject_nonfinite_recursive(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_nonfinite_recursive(item, f"{path}[{index}]")


def validate_forecast_record(
    record: Mapping[str, Any],
    *,
    authorized_scope_ids: Sequence[str] | None = None,
    expected_rights_scope: str | None = None,
    require_primary_quantiles: bool = True,
    now: datetime | None = None,
    enforce_created_after_as_of: bool = True,
) -> dict[str, Any]:
    """Validate forecast contract fields; raises ValidationError on any failure."""

    if not isinstance(record, Mapping):
        raise ValidationError("forecast record must be an object")
    keys = set(record)
    missing = REQUIRED_FIELDS - keys
    extra = keys - ALLOWED_FIELDS
    if missing:
        raise ValidationError(f"forecast missing required fields: {sorted(missing)}")
    if extra:
        raise ValidationError(f"forecast unknown fields: {sorted(extra)}")
    _reject_nonfinite_recursive(record)
    if record["schema_version"] != "1.0":
        raise ValidationError("forecast schema_version must be '1.0'")
    for field in ("forecast_id", "model_id", "feature_version", "asset_id", "rights_scope_id"):
        value = record[field]
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{field} must be a non-empty string")
    if expected_rights_scope is not None and record["rights_scope_id"] != expected_rights_scope:
        raise ValidationError("rights_scope_id does not match authorized scope")
    if authorized_scope_ids is not None and record["rights_scope_id"] not in authorized_scope_ids:
        raise ValidationError("rights_scope_id is not authorized for operation")
    if not isinstance(record["synthetic"], bool):
        raise ValidationError("synthetic must be boolean")
    if record["horizon_steps"] not in {1, 3, 6, 12} or isinstance(
        record["horizon_steps"], bool
    ):
        raise ValidationError("horizon_steps must be one of 1,3,6,12")
    if record["interval_minutes"] != 5 or isinstance(record["interval_minutes"], bool):
        raise ValidationError("interval_minutes must be 5")
    coverage = _finite_number(record["coverage"], "coverage")
    if not (0.0 <= coverage <= 1.0):
        raise ValidationError("coverage must be in [0,1]")
    if record["calibration_status"] not in {
        "calibrated",
        "uncalibrated",
        "not_applicable",
    }:
        raise ValidationError("invalid calibration_status")
    if not isinstance(record["abstain"], bool):
        raise ValidationError("abstain must be boolean")
    reason_codes = record["reason_codes"]
    if not isinstance(reason_codes, list) or any(
        not isinstance(code, str) or not code for code in reason_codes
    ):
        raise ValidationError("reason_codes must be a list of non-empty strings")
    if len(set(reason_codes)) != len(reason_codes):
        raise ValidationError("reason_codes must be unique")
    if record["abstain"] and not reason_codes:
        raise ValidationError("abstain=true requires non-empty reason_codes")

    as_of = _parse_timestamp_utc(record["as_of"], "as_of")
    created_at = _parse_timestamp_utc(record["created_at"], "created_at")
    if enforce_created_after_as_of and created_at < as_of:
        raise ValidationError("created_at must be >= as_of")
    del now

    _validate_quantiles(record.get("log_rv_quantiles"), "log_rv_quantiles")
    _validate_quantiles(record.get("return_quantiles"), "return_quantiles")
    if "iv_change_quantiles" in record:
        _validate_quantiles(record.get("iv_change_quantiles"), "iv_change_quantiles")
    if require_primary_quantiles and record.get("log_rv_quantiles") is None:
        if not record["abstain"]:
            raise ValidationError("missing primary quantiles requires abstain=true")

    probabilities = record.get("transition_probabilities")
    thresholds = record.get("transition_thresholds")
    if probabilities is not None:
        if not isinstance(probabilities, Mapping) or set(probabilities) != PROBABILITY_KEYS:
            raise ValidationError(
                "transition_probabilities must contain compression, middle, expansion"
            )
        total = 0.0
        for name in PROBABILITY_KEYS:
            p = _finite_number(probabilities[name], f"transition_probabilities.{name}")
            if not (0.0 <= p <= 1.0):
                raise ValidationError("transition probability must be in [0,1]")
            total += p
        if abs(total - 1.0) > 1e-5:
            raise ValidationError("transition probabilities must sum to 1 within 1e-5")
        if thresholds is None:
            raise ValidationError("transition_probabilities require transition_thresholds")
    if thresholds is not None:
        if not isinstance(thresholds, Mapping) or set(thresholds) != {
            "low_log_rv",
            "high_log_rv",
        }:
            raise ValidationError("transition_thresholds must contain low_log_rv/high_log_rv")
        low = _finite_number(thresholds["low_log_rv"], "transition_thresholds.low_log_rv")
        high = _finite_number(
            thresholds["high_log_rv"], "transition_thresholds.high_log_rv"
        )
        if low > high:
            raise ValidationError("low_log_rv must be <= high_log_rv")
    if "ood_score" in record and record["ood_score"] is not None:
        _finite_number(record["ood_score"], "ood_score")
    if "latent_state_id" in record and record["latent_state_id"] is not None:
        if not isinstance(record["latent_state_id"], str) or not record["latent_state_id"]:
            raise ValidationError("latent_state_id must be non-empty string or null")
    normalized = dict(record)
    normalized["as_of"] = as_of.isoformat().replace("+00:00", "Z")
    normalized["created_at"] = created_at.isoformat().replace("+00:00", "Z")
    return normalized


__all__ = ["ALLOWED_FIELDS", "REQUIRED_FIELDS", "validate_forecast_record"]
