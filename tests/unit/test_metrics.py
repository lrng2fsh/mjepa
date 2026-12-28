from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from mjepa.evaluation.forecast_contract import validate_forecast_record
from mjepa.evaluation.metrics import (
    aggregate_daily_asset_equal,
    binary_brier_score,
    binary_log_loss,
    directional_accuracy,
    expected_calibration_error,
    interval_coverage,
    interval_width,
    pinball_loss,
    quantile_loss,
)
from mjepa.exceptions import ValidationError
from tests.conftest import REPO_ROOT


def test_pinball_hand_examples_and_quantile_mean() -> None:
    assert pinball_loss(2.0, 1.0, 0.1) == pytest.approx(0.1)
    assert pinball_loss(1.0, 2.0, 0.1) == pytest.approx(0.9)
    assert pinball_loss(2.0, 2.0, 0.5) == pytest.approx(0.0)
    assert quantile_loss(2.0, 1.0, 2.0, 3.0) == pytest.approx(
        (0.1 + 0.0 + 0.1) / 3.0
    )
    with pytest.raises(ValueError):
        pinball_loss(1.0, 1.0, 0.0)


def test_daily_asset_equal_aggregation_hand_calculation() -> None:
    rows = [
        {
            "asset_id": "SYN_A",
            "decision_ts": datetime(2024, 1, 2, 14, 35, tzinfo=UTC),
            "Y_H": 2.0,
            "q10": 1.0,
            "q50": 2.0,
            "q90": 3.0,
        },
        {
            "asset_id": "SYN_B",
            "decision_ts": datetime(2024, 1, 2, 14, 40, tzinfo=UTC),
            "Y_H": 2.0,
            "q10": 1.0,
            "q50": 2.0,
            "q90": 3.0,
        },
        {
            "asset_id": "SYN_A",
            "decision_ts": datetime(2024, 1, 3, 14, 35, tzinfo=UTC),
            "Y_H": 5.0,
            "q10": 3.0,
            "q50": 4.0,
            "q90": 6.0,
        },
    ]
    result = aggregate_daily_asset_equal(rows)
    day1_loss = quantile_loss(2.0, 1.0, 2.0, 3.0)
    day2_loss = quantile_loss(5.0, 3.0, 4.0, 6.0)
    assert result["day_count"] == 2
    assert result["asset_day_count"] == 3
    assert result["loss"] == pytest.approx((day1_loss + day2_loss) / 2.0)
    assert result["daily"][0]["day"] == "2024-01-02"
    assert result["daily"][0]["loss"] == pytest.approx(day1_loss)
    # Equal asset within a day: a second row for same asset is averaged first.
    rows2 = rows[:1] + [
        {
            "asset_id": "SYN_A",
            "decision_ts": datetime(2024, 1, 2, 14, 45, tzinfo=UTC),
            "Y_H": 2.0,
            "q10": 2.0,
            "q50": 2.0,
            "q90": 2.0,
        },
        rows[1],
    ]
    result2 = aggregate_daily_asset_equal(rows2)
    assert result2["row_count"] == 3
    assert result2["asset_day_count"] == 2
    second_row_loss = quantile_loss(2.0, 2.0, 2.0, 2.0)
    asset_a_day_loss = (day1_loss + second_row_loss) / 2.0
    assert result2["daily"][0]["loss"] == pytest.approx(
        (asset_a_day_loss + day1_loss) / 2.0
    )
    assert aggregate_daily_asset_equal([])["loss"] is None


def test_calibration_coverage_width_probability_scores() -> None:
    assert interval_coverage([1.0, 2.0, 3.0], [0.0, 2.5, 2.0], [2.0, 3.0, 4.0]) == pytest.approx(
        2 / 3
    )
    assert interval_width([0.0, 2.5, 2.0], [2.0, 3.0, 4.0]) == pytest.approx(
        (2.0 + 0.5 + 2.0) / 3
    )
    assert binary_brier_score([1, 0, 1], [0.9, 0.1, 0.7]) == pytest.approx(
        (0.01 + 0.01 + 0.09) / 3
    )
    assert binary_brier_score([1, 0], [1.0, 0.0]) == pytest.approx(0.0)
    assert binary_log_loss([1, 0], [0.5, 0.5]) == pytest.approx(0.69314718, abs=1e-6)
    assert directional_accuracy([0.1, -0.1, 0.0], [0.6, 0.4, 0.5]) == pytest.approx(
        2 / 3
    )
    ece = expected_calibration_error([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], bins=10)
    assert ece["count"] == 4
    assert ece["ece"] >= 0.0
    perfect = expected_calibration_error([1, 0], [1.0, 0.0], bins=10)
    assert perfect["ece"] == pytest.approx(0.0)


def test_forecast_contract_validator_example_and_fail_closed_cases() -> None:
    example = json.loads(
        (REPO_ROOT / "contracts" / "forecast.example.json").read_text(encoding="utf-8")
    )
    normalized = validate_forecast_record(
        example, expected_rights_scope="synthetic-local"
    )
    assert normalized["forecast_id"] == "synthetic-example-001"
    bad = dict(example)
    bad["log_rv_quantiles"] = {"q10": 1.0, "q50": 0.0, "q90": 2.0}
    with pytest.raises(ValidationError, match="q10 <= q50"):
        validate_forecast_record(bad)
    bad = dict(example)
    bad["log_rv_quantiles"] = None
    with pytest.raises(ValidationError, match="abstain"):
        validate_forecast_record(bad)
    bad = dict(example)
    bad["abstain"] = True
    with pytest.raises(ValidationError, match="reason_codes"):
        validate_forecast_record(bad)
    bad = dict(example)
    bad["as_of"] = "2025-01-06T16:00:00"
    with pytest.raises(ValidationError, match="timezone"):
        validate_forecast_record(bad)
    bad = dict(example)
    bad["created_at"] = "2025-01-06T15:00:00Z"
    with pytest.raises(ValidationError, match="created_at"):
        validate_forecast_record(bad)
    bad = dict(example)
    bad["transition_probabilities"] = {
        "compression": 0.5,
        "middle": 0.5,
        "expansion": 0.5,
    }
    with pytest.raises(ValidationError, match="sum"):
        validate_forecast_record(bad)
    bad = dict(example)
    bad["transition_probabilities"] = {
        "compression": 0.2,
        "middle": 0.6,
        "expansion": 0.2,
    }
    with pytest.raises(ValidationError, match="thresholds"):
        validate_forecast_record(bad)
    bad = dict(example)
    bad["future_actual"] = 1.0
    with pytest.raises(ValidationError, match="unknown"):
        validate_forecast_record(bad)
    with pytest.raises(ValidationError, match="authorized"):
        validate_forecast_record(example, expected_rights_scope="other-scope")
    bad = dict(example)
    bad["coverage"] = float("nan")
    with pytest.raises(ValidationError):
        validate_forecast_record(bad)
