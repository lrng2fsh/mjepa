from __future__ import annotations

import numpy as np

from mjepa.evaluation.bootstrap import (
    holm_correction,
    moving_block_bootstrap_mean,
    moving_block_indices,
    paired_block_bootstrap,
)


def test_moving_block_indices_deterministic_shape_and_range() -> None:
    first = moving_block_indices(20, block_length=5, resamples=10, seed=7321)
    second = moving_block_indices(20, block_length=5, resamples=10, seed=7321)
    assert first.shape == (10, 20)
    assert np.array_equal(first, second)
    assert int(first.min()) >= 0
    assert int(first.max()) < 20
    different = moving_block_indices(20, block_length=5, resamples=10, seed=7322)
    assert not np.array_equal(first, different)


def test_identical_models_have_zero_paired_difference_and_ci() -> None:
    daily = {f"2024-01-{day:02d}": 0.5 + 0.01 * day for day in range(1, 21)}
    result = moving_block_bootstrap_mean(
        list(daily.values()), block_length=5, resamples=500, seed=7
    )
    assert result["inconclusive"] is False
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]
    paired = paired_block_bootstrap(
        daily, daily, block_length=5, resamples=500, seed=7, min_days=10
    )
    assert paired["mean_difference"] == 0.0
    assert paired["ci_low"] == 0.0
    assert paired["ci_high"] == 0.0
    assert paired["ci95_lower_positive"] is False
    assert paired["p_value_one_sided"] == 1.0


def test_paired_bootstrap_hand_difference_sensitivity_and_inconclusive() -> None:
    base = {f"day{index:02d}": float(index + 1) for index in range(70)}
    model = {day: value - 1.0 for day, value in base.items()}
    result = paired_block_bootstrap(
        base,
        model,
        block_length=5,
        resamples=1000,
        seed=7321,
        min_days=60,
    )
    assert result["n_days"] == 70
    assert result["mean_difference"] == 1.0
    assert result["ci_low"] == 1.0
    assert result["ci_high"] == 1.0
    assert result["ci95_lower_positive"] is True
    assert result["inconclusive"] is False
    assert "10" in result["sensitivity"] and "20" in result["sensitivity"]
    mean_increase = result["mean_relative_improvement"]
    assert mean_increase > 0.0

    short = paired_block_bootstrap(
        {f"d{index}": 1.0 for index in range(3)},
        {f"d{index}": 0.5 for index in range(3)},
        block_length=2,
        resamples=100,
        seed=1,
        min_days=60,
    )
    assert short["inconclusive"] is True
    assert short["reason"] == "insufficient_days"
    empty = paired_block_bootstrap({}, {}, block_length=5, resamples=10, seed=1)
    assert empty["inconclusive"] is True
    assert empty["mean_difference"] is None


def test_holm_correction_hand_family() -> None:
    adjusted = holm_correction({"A": 0.01, "B": 0.04, "C": 0.5})
    assert adjusted["A"]["adjusted_p_value"] == 0.03
    assert adjusted["B"]["adjusted_p_value"] == 0.0 + 0.08 or abs(
        adjusted["B"]["adjusted_p_value"] - 0.08
    ) < 1e-12
    assert adjusted["C"]["adjusted_p_value"] == 0.5
    assert adjusted["A"]["significant_0_05"] is True
    assert adjusted["B"]["significant_0_05"] is False
    assert adjusted["C"]["significant_0_05"] is False
