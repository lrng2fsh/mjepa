"""Decision policy: external-call denial, hard constraints and product-of-experts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from ..config import config_raw
from ..exceptions import ConfigError, RightsError
from ..provenance import canonical_json_sha256
from ..types import LoadedConfig
from .base import ALLOWED_DECISION_CATEGORIES, DecisionRequest
from .jev import MockJevAdapter, MockTransport
from .local import LocalDecisionProvider


def active_provider(
    config: LoadedConfig,
    provider: str = "local",
    *,
    mock: bool = False,
) -> str:
    raw = config_raw(config)
    limits = raw["limits"]
    optional = raw["optional"]
    assert isinstance(limits, Mapping)
    assert isinstance(optional, Mapping)
    name = str(provider).lower()
    if name == "local":
        return "local"
    if name == "jev":
        if not mock:
            raise RightsError(
                "Jev live calls are denied by default; use --mock or obtain explicit "
                "operator/provider transfer approval"
            )
        if bool(limits["allow_external_decisions"]):
            raise ConfigError(
                "mock-only M11 path cannot enable external decisions; configure separately"
            )
        return "jev-mock"
    raise ConfigError(f"unknown decision provider: {provider}")


def hard_constraint_filter(
    request: DecisionRequest,
    *,
    max_interval_width: float = 2.0,
    min_coverage: float = 0.25,
    max_ood_score: float = 0.99,
) -> dict[str, Any]:
    request.validate()
    state = request.permitted_state
    reasons: list[str] = []
    quality = state.get("quality_flags", [])
    if not isinstance(quality, list):
        quality = [str(quality)]
    if any(
        flag in {"stale", "invalid_schema", "rights_blocked", "missing_coverage"}
        for flag in quality
    ):
        reasons.append("quality_flag_block")
    coverage = float(state.get("anonymized_coverage", 0.0))
    if coverage < min_coverage:
        reasons.append("coverage_below_min")
    width = state.get("interval_width")
    if width is not None:
        if float(width) > max_interval_width:
            reasons.append("interval_too_wide")
    ood = state.get("ood_score")
    if ood is not None and float(ood) > max_ood_score:
        reasons.append("ood_above_train_threshold")
    return {
        "feasible": not reasons,
        "reasons": reasons,
        "policy_version": "hard-risk-v1",
        "provider_cannot_override": True,
    }


def product_of_experts(
    local_prior: Mapping[str, float],
    provider_probabilities: Mapping[str, float] | None,
    *,
    lambda_: float = 0.0,
    epsilon: float = 0.01,
) -> dict[str, float]:
    """Optional prior combination; lambda=0 preserves local support baseline."""

    if not local_prior:
        raise ValueError("local_prior must be non-empty")
    if not (0.0 < epsilon <= 1.0):
        raise ValueError("epsilon must be in (0,1]")
    if not math.isfinite(lambda_) or lambda_ < 0.0:
        raise ValueError("lambda_ must be finite non-negative")
    for key, value in local_prior.items():
        if key not in ALLOWED_DECISION_CATEGORIES:
            raise ValueError(f"unknown local prior key: {key}")
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError("local priors must be positive finite")
    if provider_probabilities is not None:
        for key, value in provider_probabilities.items():
            if key not in ALLOWED_DECISION_CATEGORIES:
                raise ValueError(f"unknown provider key: {key}")
            if key not in local_prior:
                raise ValueError("provider and local supports must match")
            if not math.isfinite(float(value)) or not (
                0.0 <= float(value) <= 1.0
            ):
                raise ValueError("provider probabilities must be in [0,1]")
    if lambda_ == 0.0 or provider_probabilities is None:
        total = sum(float(value) for value in local_prior.values())
        return {key: float(value) / total for key, value in local_prior.items()}
    combined: dict[str, float] = {}
    for key, prior in local_prior.items():
        provider = float(provider_probabilities.get(key, 0.0))
        combined[key] = float(prior) * max(epsilon, provider) ** float(lambda_)
    total = sum(combined.values())
    # Support is preserved for every positive local prior.
    return {key: value / total for key, value in combined.items()}


def decision_check(
    config: LoadedConfig,
    *,
    provider: str = "local",
    mock: bool = False,
    synthetic: bool = False,
) -> dict[str, Any]:
    selected = active_provider(config, provider, mock=mock)
    raw = config_raw(config)
    if not synthetic and raw["mode"] != "synthetic":
        raise RightsError("non-synthetic decision check requires approved rights")
    request = DecisionRequest(
        request_id="synthetic-decision-check-001",
        as_of=datetime.now(UTC).isoformat(),
        purpose="RESEARCH_TRIAGE",
        permitted_state={
            "forecast_horizon": 6,
            "calibrated_event_probabilities": {"expansion": 0.2, "middle": 0.6},
            "quality_flags": ["ok"],
            "anonymized_coverage": 0.8,
            "historical_evidence_summary": "synthetic rehearsal only",
            "objective": "volatility research triage",
        },
        questions={"priority": list(ALLOWED_DECISION_CATEGORIES)},
    )
    request.validate()
    hard = hard_constraint_filter(request)
    if selected == "local":
        result = LocalDecisionProvider().evaluate(request)
        mock_used = False
    else:
        adapter = MockJevAdapter(transport=MockTransport([]), budget_usd=0.0)
        result = adapter.evaluate(request)
        mock_used = True
    result_dict = result.to_dict()
    return {
        "schema_version": "1.0",
        "status": "ok" if result.status == "OK" else "warning",
        "provider": selected,
        "mock": mock_used,
        "external_call_made": False,
        "request_hash": canonical_json_sha256(request.to_payload()),
        "hard_constraints": hard,
        "decision": result_dict,
        "provider_confidence_separate_from_market_probability": True,
        "notes": [
            "no network or external API call made",
            "decision output cannot override portfolio risk or forecasts",
        ],
    }


__all__ = [
    "active_provider",
    "decision_check",
    "hard_constraint_filter",
    "product_of_experts",
]
