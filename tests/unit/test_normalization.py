from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mjepa.features.normalization import (
    RobustScaler,
    RobustScalerAccumulator,
    fit_robust_scaler,
    load_scaler,
    save_scaler,
)


def _arrays():
    surface_values = np.zeros((4, 2, 16, 8, 16), dtype=np.float64)
    surface_mask = np.zeros_like(surface_values, dtype=bool)
    context_values = np.zeros((4, 12), dtype=np.float64)
    context_mask = np.zeros((4, 12), dtype=bool)
    # Channel 0 has known values 0..4; channel 1 all invalid.
    for index, value in enumerate([0.0, 1.0, 2.0, 3.0]):
        surface_values[index, 0, 0, 0, 0] = value
        surface_mask[index, 0, 0, 0, 0] = True
    surface_values[0, 0, 0, 0, 0] = 0.0
    surface_values[1, 0, 0, 0, 0] = 1.0
    surface_values[2, 0, 0, 0, 0] = 2.0
    surface_values[3, 0, 0, 0, 0] = 4.0
    surface_mask[3, 1, 0, 0, 0] = False
    surface_values[3, 1, 0, 0, 0] = 9999.0  # invalid value must be ignored and zeroed
    for index in range(4):
        context_values[index, 0] = float(index)
        context_mask[index, 0] = True
    context_values[2, 1] = 777.0
    context_mask[2, 1] = False
    return surface_values, surface_mask, context_values, context_mask


def test_robust_scaler_median_iqr_clip_masks_and_zero_invalid() -> None:
    surface_values, surface_mask, context_values, context_mask = _arrays()
    scaler = fit_robust_scaler(
        surface_values,
        surface_mask,
        context_values,
        context_mask,
        clip=8.0,
        scale_floor=1e-6,
    )
    values = np.asarray([0.0, 1.0, 2.0, 4.0])
    expected_iqr = np.percentile(values, 75.0) - np.percentile(values, 25.0)
    assert scaler.surface_median[0] == pytest.approx(1.5)
    assert scaler.surface_scale[0] == pytest.approx(expected_iqr)
    assert scaler.surface_median[1] == 0.0
    assert scaler.surface_scale[1] == pytest.approx(1e-6)
    assert scaler.surface_valid_counts[1] == 0
    assert scaler.context_scale[1] == pytest.approx(1e-6)
    assert scaler.context_valid_counts[1] == 0

    normalized = scaler.apply_surface(surface_values, surface_mask)
    assert normalized.dtype == np.float32
    assert normalized[0, 0, 0, 0, 0] == pytest.approx((0.0 - 1.5) / expected_iqr, abs=1e-6)
    assert normalized[1, 0, 0, 0, 0] == pytest.approx((1.0 - 1.5) / expected_iqr, abs=1e-6)
    assert normalized[3, 0, 0, 0, 0] == pytest.approx((4.0 - 1.5) / expected_iqr, abs=1e-6)
    assert normalized[3, 1, 0, 0, 0] == 0.0
    assert not surface_mask[3, 1, 0, 0, 0]

    extreme = surface_values.copy()
    extreme[0, 0, 0, 0, 0] = 1_000_000.0
    normalized_extreme = scaler.apply_surface(extreme, surface_mask)
    assert normalized_extreme[0, 0, 0, 0, 0] == pytest.approx(8.0)
    assert normalized_extreme[1, 0, 0, 0, 0] == pytest.approx(
        (1.0 - 1.5) / expected_iqr, abs=1e-6
    )

    context_norm = scaler.apply_context(context_values, context_mask)
    assert context_norm.dtype == np.float32
    assert context_norm[2, 1] == 0.0
    assert not context_mask[2, 1]

    all_invalid_surface = np.zeros_like(surface_values)
    all_invalid_mask = np.zeros_like(surface_mask)
    all_invalid_context = np.zeros_like(context_values)
    all_invalid_context_mask = np.zeros_like(context_mask)
    empty_scaler = fit_robust_scaler(
        all_invalid_surface,
        all_invalid_mask,
        all_invalid_context,
        all_invalid_context_mask,
        scale_floor=1e-6,
    )
    assert np.all(empty_scaler.surface_median == 0.0)
    assert np.all(empty_scaler.surface_scale == pytest.approx(1e-6))
    empty_surface_norm = empty_scaler.apply_surface(surface_values, surface_mask)
    assert np.all(empty_surface_norm[~surface_mask] == 0.0)
    assert np.max(np.abs(empty_surface_norm[surface_mask])) <= 8.0
    empty_context_norm = empty_scaler.apply_context(context_values, context_mask)
    assert np.all(empty_context_norm[~context_mask] == 0.0)
    assert np.max(np.abs(empty_context_norm[context_mask])) <= 8.0


def test_scaler_hash_deterministic_train_only_and_future_extreme_invariant(
    tmp_path: Path,
) -> None:
    surface_values, surface_mask, context_values, context_mask = _arrays()
    first = fit_robust_scaler(
        surface_values, surface_mask, context_values, context_mask, seed=42
    )
    second = fit_robust_scaler(
        surface_values, surface_mask, context_values, context_mask, seed=42
    )
    assert first.scaler_hash == second.scaler_hash
    assert np.array_equal(first.surface_median, second.surface_median)
    path = tmp_path / "scaler.json"
    saved_hash = save_scaler(path, first)
    loaded = load_scaler(path)
    assert loaded.scaler_hash == first.scaler_hash
    assert saved_hash

    # Applying future extreme rows never changes the fitted scaler/hash.
    future = surface_values.copy()
    future[0, 0, 0, 0, 0] = 1e12
    before_hash = first.scaler_hash
    _ = first.apply_surface(future, surface_mask)
    assert first.scaler_hash == before_hash
    assert loaded.scaler_hash == before_hash

    # Group-balanced sampling caps each asset/day group deterministically.
    accumulator_a = RobustScalerAccumulator(seed=7, max_per_group=5)
    accumulator_b = RobustScalerAccumulator(seed=7, max_per_group=5)
    small = np.zeros((3, 2, 16, 8, 16), dtype=np.float64)
    small_mask = np.zeros_like(small, dtype=bool)
    small[..., 0] = 1.0
    small_mask[..., 0] = True
    huge = np.zeros_like(small)
    huge_mask = np.zeros_like(small_mask)
    huge[..., 0] = 1e9
    huge_mask[..., 0] = True
    for acc in (accumulator_a, accumulator_b):
        acc.add_group(small, small_mask, context_values[:3], context_mask[:3])
        acc.add_group(huge, huge_mask, context_values[:3], context_mask[:3])
    scaler_a = accumulator_a.fit()
    scaler_b = accumulator_b.fit()
    assert scaler_a.scaler_hash == scaler_b.scaler_hash
    assert scaler_a.surface_valid_counts[0] == 10  # 5 sampled per group
    with pytest.raises(ValueError):
        RobustScaler.from_dict({"schema_version": "2.0"})
