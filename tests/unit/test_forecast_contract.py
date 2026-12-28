from __future__ import annotations

import json

import pytest

from mjepa.evaluation.forecast_contract import validate_forecast_record
from mjepa.exceptions import ValidationError
from tests.conftest import REPO_ROOT


def _example() -> dict:
    return json.loads(
        (REPO_ROOT / "contracts" / "forecast.example.json").read_text(
            encoding="utf-8"
        )
    )


def test_forecast_example_valid_and_utc_preserved() -> None:
    normalized = validate_forecast_record(_example())
    assert normalized["schema_version"] == "1.0"
    assert normalized["forecast_id"] == "synthetic-example-001"
    assert normalized["synthetic"] is True
    assert normalized["as_of"].endswith("Z")
    assert normalized["horizon_steps"] == 6
    assert normalized["interval_minutes"] == 5
    assert normalized["transition_probabilities"] is None


def test_forecast_contract_rejects_bad_fields_ranges_and_future_actuals() -> None:
    base = _example()
    cases: list[tuple[dict, str]] = []
    bad = dict(base)
    bad["schema_version"] = "2.0"
    cases.append((bad, "schema_version"))
    bad = dict(base)
    bad["unknown"] = 1
    cases.append((bad, "unknown"))
    bad = dict(base)
    del bad["model_id"]
    cases.append((bad, "missing"))
    bad = dict(base)
    bad["horizon_steps"] = 2
    cases.append((bad, "horizon_steps"))
    bad = dict(base)
    bad["interval_minutes"] = 1
    cases.append((bad, "interval_minutes"))
    bad = dict(base)
    bad["coverage"] = 1.2
    cases.append((bad, "coverage"))
    bad = dict(base)
    bad["as_of"] = "2025-01-06T16:00:00"
    cases.append((bad, "timezone"))
    bad = dict(base)
    bad["created_at"] = "2025-01-06T15:00:00Z"
    cases.append((bad, "created_at"))
    bad = dict(base)
    bad["log_rv_quantiles"] = {"q10": 1.0, "q50": 0.0, "q90": 2.0}
    cases.append((bad, "q10 <= q50"))
    bad = dict(base)
    bad["log_rv_quantiles"] = None
    cases.append((bad, "abstain"))
    bad = dict(base)
    bad["abstain"] = True
    cases.append((bad, "reason_codes"))
    bad = dict(base)
    bad["transition_probabilities"] = {
        "compression": 0.5,
        "middle": 0.5,
        "expansion": 0.5,
    }
    cases.append((bad, "sum"))
    bad = dict(base)
    bad["transition_probabilities"] = {
        "compression": 0.2,
        "middle": 0.6,
        "expansion": 0.2,
    }
    cases.append((bad, "thresholds"))
    bad = dict(base)
    bad["future_actual"] = 1.0
    cases.append((bad, "unknown"))
    for payload, pattern in cases:
        with pytest.raises(ValidationError, match=pattern):
            validate_forecast_record(payload)
    with pytest.raises(ValidationError, match="authorized"):
        validate_forecast_record(base, expected_rights_scope="other-scope")
    with pytest.raises(ValidationError, match="authorized"):
        validate_forecast_record(base, authorized_scope_ids=["other-scope"])
