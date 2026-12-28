"""Mock-only Jev adapter with validation, retry, timeout and circuit breaker."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from ..exceptions import ValidationError
from .base import (
    ALLOWED_DECISION_CATEGORIES,
    DecisionRequest,
    DecisionResult,
    validate_decision_result,
)


class MockTransport:
    """Fake transport queue: no network, credentials, or external calls."""

    def __init__(
        self,
        responses: list[Mapping[str, Any] | Exception | None],
        *,
        latency_ms: float = 1.0,
    ) -> None:
        self.responses = list(responses)
        self.latency_ms = float(latency_ms)
        self.calls = 0

    def __call__(self, request: DecisionRequest) -> Mapping[str, Any]:
        del request
        self.calls += 1
        if not self.responses:
            return {
                "status": "OK",
                "classifications": {"priority": "NO_RESEARCH"},
                "probabilities": {category: 0.2 for category in ALLOWED_DECISION_CATEGORIES},
                "provider_confidence": 0.5,
                "reason_codes": [],
                "estimated_tokens": 12,
                "billed_tokens": 0,
                "cost_usd": 0.0,
            }
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if item is None:
            return {
                "status": "OK",
                "classifications": {"priority": "NO_RESEARCH"},
                "probabilities": {category: 0.2 for category in ALLOWED_DECISION_CATEGORIES},
                "provider_confidence": 0.5,
                "reason_codes": [],
                "estimated_tokens": 12,
                "billed_tokens": 0,
                "cost_usd": 0.0,
            }
        return item


class MockJevAdapter:
    """Jev-shaped provider contract using only fake responses (default disabled)."""

    provider_id = "jev-mock"
    provider_version = "mock-1.0"

    def __init__(
        self,
        transport: Callable[[DecisionRequest], Mapping[str, Any]] | None = None,
        *,
        timeout_seconds: float = 2.0,
        max_retries: int = 1,
        circuit_failure_threshold: int = 3,
        budget_usd: float = 0.0,
    ) -> None:
        if timeout_seconds <= 0.0 or timeout_seconds > 2.0:
            raise ValidationError("mock timeout must be in (0,2] seconds")
        if max_retries not in {0, 1}:
            raise ValidationError("mock max_retries must be 0 or 1")
        if circuit_failure_threshold < 1:
            raise ValidationError("circuit threshold must be positive")
        if budget_usd < 0.0:
            raise ValidationError("budget_usd must be non-negative")
        self.transport = transport or MockTransport([])
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.circuit_failure_threshold = int(circuit_failure_threshold)
        self.budget_usd = float(budget_usd)
        self.spent_usd = 0.0
        self.consecutive_failures = 0
        self.circuit_open = False
        self.call_count = 0

    def _error(
        self,
        request: DecisionRequest,
        *,
        code: str,
        latency_ms: float,
        estimated_tokens: int,
        billed_tokens: int,
        cost_usd: float,
    ) -> DecisionResult:
        return DecisionResult(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            request_id=request.request_id,
            result_at=datetime.now(UTC).isoformat(),
            status="ERROR",
            classifications={},
            probabilities=None,
            provider_confidence=None,
            reason_codes=[code],
            estimated_tokens=estimated_tokens,
            billed_tokens=billed_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            state_hash=request.state_hash,
            policy_version=request.policy_version,
        )

    def evaluate(self, request: DecisionRequest) -> DecisionResult:
        request.validate()
        payload = request.to_payload()
        import json

        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        estimated_tokens = max(1, (len(raw) + 3) // 4)
        if self.circuit_open:
            return self._error(
                request,
                code="circuit_open",
                latency_ms=0.0,
                estimated_tokens=estimated_tokens,
                billed_tokens=0,
                cost_usd=0.0,
            )
        started = time.perf_counter()
        attempts = 0
        last_error = "provider_error"
        try:
            while attempts <= self.max_retries:
                attempts += 1
                self.call_count += 1
                try:
                    raw_response = self.transport(request)
                    elapsed = (time.perf_counter() - started) * 1000.0
                    if elapsed > self.timeout_seconds * 1000.0:
                        raise TimeoutError("mock timeout exceeded")
                    response = dict(raw_response)
                    status = str(response.get("status", "ERROR"))
                    probabilities = response.get("probabilities")
                    classifications = response.get("classifications", {})
                    if probabilities is not None:
                        if not isinstance(probabilities, Mapping):
                            raise ValidationError("probabilities must be object")
                        for key, value in probabilities.items():
                            if key not in ALLOWED_DECISION_CATEGORIES:
                                raise ValidationError(f"unknown choice key: {key}")
                            if not isinstance(value, (int, float)) or isinstance(
                                value, bool
                            ):
                                raise ValidationError("probability must be numeric")
                            if not (0.0 <= float(value) <= 1.0):
                                raise ValidationError("probability out of range")
                    if status == "OK" and not classifications and not probabilities:
                        raise ValidationError("OK response missing classifications")
                    cost = float(response.get("cost_usd", 0.0))
                    if cost < 0.0 or self.spent_usd + cost > self.budget_usd:
                        raise ValidationError("mock budget exceeded")
                    result = DecisionResult(
                        provider_id=self.provider_id,
                        provider_version=self.provider_version,
                        request_id=request.request_id,
                        result_at=datetime.now(UTC).isoformat(),
                        status=status,
                        classifications=dict(classifications),
                        probabilities=(
                            {str(k): float(v) for k, v in probabilities.items()}
                            if isinstance(probabilities, Mapping)
                            else None
                        ),
                        provider_confidence=(
                            float(response["provider_confidence"])
                            if response.get("provider_confidence") is not None
                            else None
                        ),
                        reason_codes=list(response.get("reason_codes", [])),
                        estimated_tokens=int(
                            response.get("estimated_tokens", estimated_tokens)
                        ),
                        billed_tokens=int(response.get("billed_tokens", 0)),
                        cost_usd=cost,
                        latency_ms=float(response.get("latency_ms", elapsed)),
                        state_hash=request.state_hash,
                        policy_version=request.policy_version,
                    )
                    validate_decision_result(result.to_dict(), request=request)
                    self.consecutive_failures = 0
                    self.spent_usd += cost
                    return result
                except TimeoutError:
                    last_error = "timeout"
                except (ValidationError, ValueError, KeyError):
                    last_error = "invalid_response"
                except Exception:
                    last_error = "provider_error"
        except Exception:
            last_error = "provider_error"
        elapsed = (time.perf_counter() - started) * 1000.0
        self.consecutive_failures += attempts
        if self.consecutive_failures >= self.circuit_failure_threshold:
            self.circuit_open = True
        return self._error(
            request,
            code=last_error,
            latency_ms=elapsed,
            estimated_tokens=estimated_tokens,
            billed_tokens=0,
            cost_usd=0.0,
        )


__all__ = ["MockJevAdapter", "MockTransport"]
