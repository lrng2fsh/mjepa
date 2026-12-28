"""Deterministic local quality/uncertainty decision comparator."""

from __future__ import annotations

from datetime import UTC, datetime

from .base import DecisionRequest, DecisionResult


class LocalDecisionProvider:
    provider_id = "local-rule"
    provider_version = "1.0"

    def evaluate(self, request: DecisionRequest) -> DecisionResult:
        request.validate()
        state = request.permitted_state
        coverage = float(state.get("anonymized_coverage", 0.0))
        flags = state.get("quality_flags", [])
        if not isinstance(flags, list):
            flags = [str(flags)]
        quality_ok = bool(coverage >= 0.25) and not any(
            flag in {"stale", "invalid_schema", "rights_blocked", "missing_coverage"}
            for flag in flags
        )
        if not quality_ok:
            return DecisionResult(
                provider_id=self.provider_id,
                provider_version=self.provider_version,
                request_id=request.request_id,
                result_at=datetime.now(UTC).isoformat(),
                status="ABSTAIN",
                classifications={},
                probabilities=None,
                provider_confidence=None,
                reason_codes=["insufficient_quality_or_coverage"],
                estimated_tokens=0,
                billed_tokens=0,
                cost_usd=0.0,
                latency_ms=0.0,
                state_hash=request.state_hash,
                policy_version=request.policy_version,
            )
        objective = str(state.get("objective", "")).lower()
        if "quality" in objective or "coverage" in objective:
            category = "DATA_QUALITY_REVIEW"
        elif "volatility" in objective or "variance" in objective:
            category = "VOLATILITY_TIMING"
        elif "skew" in objective:
            category = "SKEW_RESEARCH"
        elif "direction" in objective:
            category = "DIRECTIONAL_TIMING"
        else:
            category = "NO_RESEARCH"
        # Deterministic, modest rule prior; never a calibrated market probability.
        scores = {
            "NO_RESEARCH": 0.2,
            "VOLATILITY_TIMING": 0.2,
            "DIRECTIONAL_TIMING": 0.2,
            "SKEW_RESEARCH": 0.2,
            "DATA_QUALITY_REVIEW": 0.2,
        }
        scores[category] = 0.6
        total = sum(scores.values())
        probabilities = {key: value / total for key, value in scores.items()}
        classifications = {"priority": category}
        for question, choices in request.questions.items():
            if not any(choice == category for choice in choices):
                classifications[question] = choices[0]
        return DecisionResult(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            request_id=request.request_id,
            result_at=datetime.now(UTC).isoformat(),
            status="OK",
            classifications=classifications,
            probabilities=probabilities,
            provider_confidence=None,
            reason_codes=[],
            estimated_tokens=0,
            billed_tokens=0,
            cost_usd=0.0,
            latency_ms=0.0,
            state_hash=request.state_hash,
            policy_version=request.policy_version,
        )


__all__ = ["LocalDecisionProvider"]
