from __future__ import annotations

import pytest

from mjepa.research.cohort import paired_cohort_comparison, sequential_gate_h1_h3


def test_paired_cohort_common_days_preserves_losing_cases() -> None:
    baseline = {
        "2024-01-02": 1.0,
        "2024-01-03": 1.0,
        "2024-01-04": 1.0,
        "2024-01-05": 1.0,
    }
    model = {
        "2024-01-02": 0.5,
        "2024-01-03": 1.5,
        "2024-01-04": 0.5,
        "2024-01-05": 0.5,
        "2024-01-08": 0.0,  # extra model day excluded by exact common intersection
    }
    result = paired_cohort_comparison(
        baseline,
        model,
        block_length=2,
        resamples=200,
        seed=7,
        min_days=4,
        min_relative_improvement=0.02,
    )
    assert result["n_baseline_days"] == 4
    assert result["n_model_days"] == 5
    assert result["n_common_days"] == 4
    assert result["excluded_model_days"] == ["2024-01-08"]
    assert result["excluded_baseline_days"] == []
    assert result["common_only"] is True
    assert result["losing_cases_preserved"] is True
    # Differences: +0.5, -0.5, +0.5, +0.5 => mean 0.25; day 2 loss is kept.
    assert result["bootstrap"]["mean_difference"] == pytest.approx(0.25)
    assert result["baseline_mean"] == pytest.approx(1.0)
    assert result["model_mean"] == pytest.approx(0.75)
    assert result["bootstrap"]["mean_relative_improvement"] == pytest.approx(0.25)
    assert len(result["paired_daily_sha256"]) == 64
    assert len(result["common_days"]) == 4


def test_paired_cohort_ci_insufficient_days_and_nonfinite_fail_closed() -> None:
    baseline = {f"2024-01-{day:02d}": 2.0 for day in range(1, 11)}
    model = {day: 1.0 for day in baseline}
    improved = paired_cohort_comparison(
        baseline,
        model,
        block_length=2,
        resamples=200,
        seed=11,
        min_days=10,
    )
    assert improved["bootstrap"]["mean_difference"] == pytest.approx(1.0)
    assert improved["bootstrap"]["ci_low"] == pytest.approx(1.0)
    assert improved["passes_improvement_threshold"] is True

    short = paired_cohort_comparison(
        {day: 2.0 for day in list(baseline)[:3]},
        {day: 1.0 for day in list(baseline)[:3]},
        block_length=2,
        resamples=100,
        seed=11,
        min_days=60,
    )
    assert short["bootstrap"]["inconclusive"] is True
    assert short["passes_improvement_threshold"] is False

    with pytest.raises(ValueError, match="non-finite"):
        paired_cohort_comparison(
            {"2024-01-02": float("nan")}, {"2024-01-02": 1.0}
        )


def test_sequential_primary_family_h1_before_h3() -> None:
    h1_pass = {"passed": True}
    h3_pass = {"passed": True}
    both = sequential_gate_h1_h3(h1_pass, h3_pass)
    assert both["h3_confirmatory_allowed"] is True
    assert both["h3_confirmatory_passed"] is True
    assert both["decision"] == "H1_PASS_H3_PASS"

    h1_fail = sequential_gate_h1_h3({"passed": False}, h3_pass)
    assert h1_fail["h3_confirmatory_allowed"] is False
    assert h1_fail["h3_confirmatory_passed"] is False
    assert h1_fail["decision"] == "H1_FAIL_STOP_PRIMARY_CHAIN"
    assert h1_fail["primary_family"] == ["H1", "H3"]

    h3_fail = sequential_gate_h1_h3(h1_pass, {"passed": False})
    assert h3_fail["h3_confirmatory_allowed"] is True
    assert h3_fail["h3_confirmatory_passed"] is False
    assert h3_fail["decision"] == "H1_PASS_H3_FAIL"
