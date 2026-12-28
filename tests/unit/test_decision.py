from __future__ import annotations

import pytest

from mjepa.config import load_config
from mjepa.decision.base import (
    ALLOWED_DECISION_CATEGORIES,
    DecisionRequest,
    DecisionResult,
    validate_decision_result,
)
from mjepa.decision.evaluation import compare_top_k, top_k_recall
from mjepa.decision.jev import MockJevAdapter, MockTransport
from mjepa.decision.local import LocalDecisionProvider
from mjepa.decision.policy import (
    active_provider,
    hard_constraint_filter,
    product_of_experts,
)
from mjepa.exceptions import ConfigError, RightsError, ValidationError
from tests.conftest import REPO_ROOT


def _request(**state_overrides: object) -> DecisionRequest:
    state = {
        "forecast_horizon": 6,
        "calibrated_event_probabilities": {"expansion": 0.2, "middle": 0.6},
        "quality_flags": ["ok"],
        "anonymized_coverage": 0.8,
        "historical_evidence_summary": "synthetic evidence summary",
        "objective": "volatility research triage",
    }
    state.update(state_overrides)
    return DecisionRequest(
        request_id="req-1",
        as_of="2025-01-06T16:00:00Z",
        purpose="RESEARCH_TRIAGE",
        permitted_state=state,
        questions={"priority": list(ALLOWED_DECISION_CATEGORIES)},
    )


def test_decision_request_allowlist_injection_limits_and_timezone() -> None:
    request = _request()
    request.validate()
    assert len(request.state_hash) == 64
    bad = _request(quotes=[{"bid": 1.0}])
    with pytest.raises(ValidationError, match="unknown fields"):
        bad.validate()
    bad = _request(objective={"api_key": "secret"})
    with pytest.raises(ValidationError, match="forbidden"):
        bad.validate()
    bad = _request(anonymized_coverage=0.5)
    bad.as_of = "2025-01-06T16:00:00"
    with pytest.raises(ValidationError, match="timezone"):
        bad.validate()
    bad = DecisionRequest(
        request_id="req-2",
        as_of="2025-01-06T16:00:00Z",
        purpose="RESEARCH_TRIAGE",
        permitted_state={"objective": "x" * 20_000},
        questions={"priority": ["NO_RESEARCH"]},
    )
    with pytest.raises(ValidationError, match="byte limit|tokens"):
        bad.validate()
    bad = DecisionRequest(
        request_id="req-3",
        as_of="2025-01-06T16:00:00Z",
        purpose="RESEARCH_TRIAGE",
        permitted_state={"objective": "x"},
        questions={"priority": ["UNKNOWN_CHOICE"]},
    )
    with pytest.raises(ValidationError, match="unknown choice"):
        bad.validate()


def test_local_provider_deterministic_and_abstains_on_quality() -> None:
    request = _request()
    first = LocalDecisionProvider().evaluate(request)
    second = LocalDecisionProvider().evaluate(request)
    assert first.status == "OK"
    assert first.classifications["priority"] == "VOLATILITY_TIMING"
    assert first.probabilities is not None
    assert sum(first.probabilities.values()) == pytest.approx(1.0)
    assert first.provider_confidence is None
    assert first.cost_usd == 0.0
    assert first.to_dict()["request_id"] == second.to_dict()["request_id"]
    assert first.probabilities == second.probabilities

    low = LocalDecisionProvider().evaluate(_request(anonymized_coverage=0.1))
    assert low.status == "ABSTAIN"
    assert low.probabilities is None
    assert low.reason_codes == ["insufficient_quality_or_coverage"]
    stale = LocalDecisionProvider().evaluate(_request(quality_flags=["stale"]))
    assert stale.status == "ABSTAIN"
    assert hard_constraint_filter(request)["feasible"] is True
    hard = hard_constraint_filter(_request(anonymized_coverage=0.05))
    assert hard["feasible"] is False
    assert "coverage_below_min" in hard["reasons"]
    assert hard["provider_cannot_override"] is True


def test_result_validation_rejects_unknown_choices_bad_probabilities_and_costs() -> None:
    request = _request()
    valid = LocalDecisionProvider().evaluate(request).to_dict()
    validate_decision_result(valid, request=request)
    bad = dict(valid)
    bad["probabilities"] = {"UNKNOWN": 1.0}
    with pytest.raises(ValidationError, match="unknown decision probability"):
        validate_decision_result(bad)
    bad = dict(valid)
    bad["probabilities"] = {"NO_RESEARCH": 0.6, "VOLATILITY_TIMING": 0.6}
    with pytest.raises(ValidationError, match="sum to 1"):
        validate_decision_result(bad)
    bad = dict(valid)
    bad["classifications"] = {"priority": "NOT_A_CHOICE"}
    with pytest.raises(ValidationError, match="unknown choice"):
        validate_decision_result(bad)
    bad = dict(valid)
    bad["cost_usd"] = float("nan")
    with pytest.raises(ValidationError, match="cost_usd"):
        validate_decision_result(bad)
    bad = dict(valid)
    bad["status"] = "ABSTAIN"
    bad["reason_codes"] = []
    with pytest.raises(ValidationError, match="reason_codes"):
        validate_decision_result(bad)
    result = DecisionResult(
        provider_id="x",
        provider_version="1",
        request_id=request.request_id,
        result_at="2025-01-06T16:01:00Z",
        status="ERROR",
        reason_codes=["timeout"],
        state_hash=request.state_hash,
        policy_version=request.policy_version,
    )
    validate_decision_result(result.to_dict())


def test_provider_policy_default_denial_and_product_of_experts() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    assert active_provider(config, "local") == "local"
    assert active_provider(config, "jev", mock=True) == "jev-mock"
    with pytest.raises(RightsError, match="denied by default"):
        active_provider(config, "jev", mock=False)
    with pytest.raises(ConfigError, match="unknown decision provider"):
        active_provider(config, "other")
    prior = {"NO_RESEARCH": 0.6, "VOLATILITY_TIMING": 0.4}
    baseline = product_of_experts(prior, None, lambda_=0.0)
    assert baseline == pytest.approx(prior)
    provider = {"NO_RESEARCH": 0.2, "VOLATILITY_TIMING": 0.8}
    combined = product_of_experts(prior, provider, lambda_=1.0, epsilon=0.01)
    expected = {"NO_RESEARCH": 0.6 * 0.2, "VOLATILITY_TIMING": 0.4 * 0.8}
    total = sum(expected.values())
    assert combined == pytest.approx(
        {key: value / total for key, value in expected.items()}
    )
    with pytest.raises(ValueError, match="supports must match"):
        product_of_experts(prior, {"SKEW_RESEARCH": 1.0}, lambda_=1.0)
    with pytest.raises(ValueError, match="positive finite"):
        product_of_experts({"NO_RESEARCH": 0.0}, None)
    with pytest.raises(ValueError, match="lambda"):
        product_of_experts(prior, provider, lambda_=-1.0)


def test_mock_adapter_retry_timeout_validation_and_circuit() -> None:
    request = _request()
    transport = MockTransport([TimeoutError("mock"), None])
    adapter = MockJevAdapter(transport=transport, budget_usd=0.0)
    result = adapter.evaluate(request)
    assert result.status == "OK"
    assert transport.calls == 2
    assert adapter.consecutive_failures == 0

    invalid = MockJevAdapter(
        transport=MockTransport(
            [
                {
                    "status": "OK",
                    "classifications": {"priority": "UNKNOWN"},
                    "probabilities": None,
                    "reason_codes": [],
                    "estimated_tokens": 1,
                    "billed_tokens": 0,
                    "cost_usd": 0.0,
                }
            ]
        ),
        max_retries=0,
    )
    invalid_result = invalid.evaluate(request)
    assert invalid_result.status == "ERROR"
    assert invalid_result.reason_codes == ["invalid_response"]

    budget_adapter = MockJevAdapter(
        transport=MockTransport(
            [
                {
                    "status": "OK",
                    "classifications": {"priority": "NO_RESEARCH"},
                    "probabilities": None,
                    "reason_codes": [],
                    "estimated_tokens": 1,
                    "billed_tokens": 0,
                    "cost_usd": 0.5,
                }
            ]
        ),
        budget_usd=0.0,
        max_retries=0,
    )
    assert budget_adapter.evaluate(request).reason_codes == ["invalid_response"]

    failing = MockJevAdapter(
        transport=MockTransport(
            [RuntimeError("a"), RuntimeError("b"), RuntimeError("c"), RuntimeError("d")]
        ),
        max_retries=0,
        circuit_failure_threshold=3,
    )
    assert failing.evaluate(request).status == "ERROR"
    assert failing.evaluate(request).status == "ERROR"
    assert failing.evaluate(request).status == "ERROR"
    assert failing.circuit_open is True
    opened = failing.evaluate(request)
    assert opened.reason_codes == ["circuit_open"]
    with pytest.raises(ValidationError, match="timeout"):
        MockJevAdapter(timeout_seconds=3.0)


def test_top_k_recall_equal_budget_helper() -> None:
    local = top_k_recall(["a", "b", "c"], {"a", "c"}, k=2)
    assert local["recall"] == pytest.approx(0.5)
    provider = top_k_recall(["a", "c", "b"], {"a", "c"}, k=2)
    assert provider["recall"] == pytest.approx(1.0)
    comparison = compare_top_k(["a", "b", "c"], ["a", "c", "b"], {"a", "c"}, k=2)
    assert comparison["recall_delta"] == pytest.approx(0.5)
    assert comparison["same_budget"] is True
    assert comparison["scientific_pass"] is False
    with pytest.raises(ValueError, match="k must be positive"):
        top_k_recall(["a"], {"a"}, k=0)
