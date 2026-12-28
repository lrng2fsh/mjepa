"""Typed DecisionRequest/DecisionResult contracts with fail-closed allowlists."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..exceptions import ValidationError
from ..provenance import canonical_json_sha256

ALLOWED_DECISION_CATEGORIES: tuple[str, ...] = (
    "NO_RESEARCH",
    "VOLATILITY_TIMING",
    "DIRECTIONAL_TIMING",
    "SKEW_RESEARCH",
    "DATA_QUALITY_REVIEW",
)
ALLOWED_PURPOSES = frozenset({"RESEARCH_TRIAGE", "CANDIDATE_MODE_PRIOR"})
ALLOWED_STATUSES = frozenset({"OK", "ABSTAIN", "ERROR"})
ALLOWED_PERMITTED_STATE_KEYS = frozenset(
    {
        "forecast_horizon",
        "calibrated_event_probabilities",
        "quality_flags",
        "anonymized_coverage",
        "historical_evidence_summary",
        "objective",
    }
)
FORBIDDEN_STATE_KEYS = frozenset(
    {
        "quotes",
        "ticks",
        "ticker",
        "tickers",
        "symbol",
        "symbols",
        "asset_id",
        "positions",
        "portfolio",
        "embeddings",
        "embedding",
        "latent",
        "raw_quotes",
        "api_key",
        "secret",
        "token",
        "credentials",
    }
)
MAX_ESTIMATED_INPUT_TOKENS = 4096
MAX_PAYLOAD_BYTES = 16_384


def _parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("timestamp must be non-empty")
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValidationError("invalid ISO timestamp") from exc
    if parsed.tzinfo is None:
        raise ValidationError("timestamp must include timezone")
    return parsed.astimezone(UTC)


def _reject_forbidden_keys(value: Any, path: str = "state") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).lower()
            if normalized in FORBIDDEN_STATE_KEYS:
                raise ValidationError(f"forbidden raw/credential field in {path}: {key}")
            _reject_forbidden_keys(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_forbidden_keys(item, f"{path}[{index}]")


@dataclass
class DecisionRequest:
    request_id: str
    as_of: str
    purpose: str
    permitted_state: dict[str, Any]
    questions: dict[str, list[str]]
    policy_version: str = "decision-policy-v1"

    def validate(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValidationError("request_id must be non-empty")
        _parse_utc(self.as_of)
        if self.purpose not in ALLOWED_PURPOSES:
            raise ValidationError(f"unsupported purpose: {self.purpose}")
        if not isinstance(self.permitted_state, Mapping):
            raise ValidationError("permitted_state must be an object")
        unknown = set(self.permitted_state) - ALLOWED_PERMITTED_STATE_KEYS
        if unknown:
            raise ValidationError(f"permitted_state unknown fields: {sorted(unknown)}")
        _reject_forbidden_keys(self.permitted_state)
        if not isinstance(self.questions, Mapping) or not self.questions:
            raise ValidationError("questions must be a non-empty object")
        for key, choices in self.questions.items():
            if not isinstance(key, str) or not key.strip():
                raise ValidationError("question key must be non-empty")
            if not isinstance(choices, list) or not choices:
                raise ValidationError("each question requires allowed choice keys")
            for choice in choices:
                if not isinstance(choice, str) or choice not in ALLOWED_DECISION_CATEGORIES:
                    raise ValidationError(f"unknown choice key: {choice}")
            if len(set(choices)) != len(choices):
                raise ValidationError("question choices must be unique")
        payload = self.to_payload()
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_PAYLOAD_BYTES:
            raise ValidationError("decision payload exceeds byte limit")
        estimated_tokens = max(1, (len(raw) + 3) // 4)
        if estimated_tokens > MAX_ESTIMATED_INPUT_TOKENS:
            raise ValidationError("decision payload exceeds 4096 estimated input tokens")

    def to_payload(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "as_of": self.as_of,
            "purpose": self.purpose,
            "permitted_state": self.permitted_state,
            "questions": self.questions,
            "policy_version": self.policy_version,
        }

    @property
    def state_hash(self) -> str:
        return canonical_json_sha256(self.to_payload())


def validate_decision_result(
    result: Mapping[str, Any],
    *,
    request: DecisionRequest | None = None,
) -> dict[str, Any]:
    required = {
        "provider_id",
        "provider_version",
        "request_id",
        "result_at",
        "status",
        "classifications",
        "probabilities",
        "provider_confidence",
        "reason_codes",
        "estimated_tokens",
        "billed_tokens",
        "cost_usd",
        "latency_ms",
        "state_hash",
        "policy_version",
    }
    keys = set(result)
    if keys != required:
        missing = sorted(required - keys)
        extra = sorted(keys - required)
        raise ValidationError(
            f"decision result fields mismatch; missing={missing} extra={extra}"
        )
    if result["status"] not in ALLOWED_STATUSES:
        raise ValidationError("invalid decision result status")
    for field_name in ("provider_id", "provider_version", "request_id", "policy_version"):
        value = result[field_name]
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{field_name} must be non-empty")
    _parse_utc(str(result["result_at"]))
    probabilities = result["probabilities"]
    if probabilities is not None:
        if not isinstance(probabilities, Mapping):
            raise ValidationError("probabilities must be an object or null")
        total = 0.0
        for key, value in probabilities.items():
            if key not in ALLOWED_DECISION_CATEGORIES:
                raise ValidationError(f"unknown decision probability key: {key}")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValidationError("decision probability must be numeric")
            number = float(value)
            if not math.isfinite(number) or not (0.0 <= number <= 1.0):
                raise ValidationError("decision probability out of [0,1]")
            total += number
        if probabilities and abs(total - 1.0) > 1e-5:
            raise ValidationError("decision probabilities must sum to 1 within 1e-5")
    classifications = result["classifications"]
    if not isinstance(classifications, Mapping):
        raise ValidationError("classifications must be an object")
    for key, value in classifications.items():
        if not isinstance(key, str) or not key.strip():
            raise ValidationError("classification keys must be non-empty strings")
        if request is not None and key not in request.questions:
            raise ValidationError(f"unknown classification question: {key}")
        if not isinstance(value, str) or value not in ALLOWED_DECISION_CATEGORIES:
            raise ValidationError(f"unknown choice key: {value}")
    confidence = result["provider_confidence"]
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValidationError("provider_confidence must be numeric or null")
        if not math.isfinite(float(confidence)) or not (0.0 <= float(confidence) <= 1.0):
            raise ValidationError("provider_confidence must be in [0,1]")
    reason_codes = result["reason_codes"]
    if not isinstance(reason_codes, list) or any(
        not isinstance(item, str) or not item for item in reason_codes
    ):
        raise ValidationError("reason_codes must be strings")
    for numeric_field in ("estimated_tokens", "billed_tokens"):
        value = result[numeric_field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValidationError(f"{numeric_field} must be non-negative integer")
    for numeric_field in ("cost_usd", "latency_ms"):
        value = result[numeric_field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{numeric_field} must be numeric")
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValidationError(f"{numeric_field} must be non-negative finite")
    if request is not None:
        if result["request_id"] != request.request_id:
            raise ValidationError("decision result request_id mismatch")
        if result["state_hash"] != request.state_hash:
            raise ValidationError("decision result state_hash mismatch")
        if result["policy_version"] != request.policy_version:
            raise ValidationError("decision result policy_version mismatch")
    if result["status"] == "OK" and not probabilities and not classifications:
        raise ValidationError("OK decision result requires classifications or probabilities")
    if result["status"] in {"ABSTAIN", "ERROR"} and not reason_codes:
        raise ValidationError("ABSTAIN/ERROR decision requires reason_codes")
    return dict(result)


@dataclass
class DecisionResult:
    provider_id: str
    provider_version: str
    request_id: str
    result_at: str
    status: str
    classifications: dict[str, str] = field(default_factory=dict)
    probabilities: dict[str, float] | None = None
    provider_confidence: float | None = None
    reason_codes: list[str] = field(default_factory=list)
    estimated_tokens: int = 0
    billed_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    state_hash: str = ""
    policy_version: str = "decision-policy-v1"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "provider_id": self.provider_id,
            "provider_version": self.provider_version,
            "request_id": self.request_id,
            "result_at": self.result_at,
            "status": self.status,
            "classifications": self.classifications,
            "probabilities": self.probabilities,
            "provider_confidence": self.provider_confidence,
            "reason_codes": self.reason_codes,
            "estimated_tokens": self.estimated_tokens,
            "billed_tokens": self.billed_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "state_hash": self.state_hash,
            "policy_version": self.policy_version,
        }
        return validate_decision_result(payload)


__all__ = [
    "ALLOWED_DECISION_CATEGORIES",
    "ALLOWED_PERMITTED_STATE_KEYS",
    "ALLOWED_PURPOSES",
    "ALLOWED_STATUSES",
    "DecisionRequest",
    "DecisionResult",
    "validate_decision_result",
]
