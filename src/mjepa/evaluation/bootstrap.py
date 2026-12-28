"""Dependence-aware moving-block bootstrap and multiple-comparison reporting."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def moving_block_indices(
    n: int,
    *,
    block_length: int,
    resamples: int,
    seed: int,
) -> np.ndarray:
    if n <= 0 or block_length <= 0 or resamples <= 0:
        raise ValueError("invalid bootstrap dimensions")
    rng = np.random.default_rng(seed)
    block = min(int(block_length), n)
    blocks_needed = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(resamples, blocks_needed))
    offsets = np.arange(block)
    indices = (starts[:, :, None] + offsets[None, None, :]).reshape(resamples, -1)[:, :n]
    return indices


def moving_block_bootstrap_mean(
    values: Sequence[float],
    *,
    block_length: int = 5,
    resamples: int = 10000,
    seed: int = 7321,
    confidence: float = 0.95,
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        return {
            "n": int(array.size),
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "block_length": int(block_length),
            "resamples": int(resamples),
            "seed": int(seed),
            "inconclusive": True,
        }
    indices = moving_block_indices(
        array.size,
        block_length=block_length,
        resamples=resamples,
        seed=seed,
    )
    boot_means = np.mean(array[indices], axis=1)
    alpha = (1.0 - confidence) / 2.0
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
        "block_length": int(block_length),
        "resamples": int(resamples),
        "seed": int(seed),
        "inconclusive": False,
    }


def paired_block_bootstrap(
    baseline_daily: Mapping[str, float],
    model_daily: Mapping[str, float],
    *,
    block_length: int = 5,
    resamples: int = 10000,
    seed: int = 7321,
    min_days: int = 60,
    confidence: float = 0.95,
    sensitivity_blocks: Sequence[int] = (5, 10, 20),
) -> dict[str, Any]:
    """Paired daily loss difference d = L_baseline - L_model."""

    days = sorted(set(baseline_daily) & set(model_daily))
    base = np.asarray([float(baseline_daily[day]) for day in days], dtype=np.float64)
    model = np.asarray([float(model_daily[day]) for day in days], dtype=np.float64)
    if base.size == 0:
        return {
            "n_days": 0,
            "mean_difference": None,
            "ci_low": None,
            "ci_high": None,
            "mean_relative_improvement": None,
            "relative_ci_low": None,
            "relative_ci_high": None,
            "p_value_one_sided": None,
            "inconclusive": True,
            "reason": "no_paired_days",
            "sensitivity": {},
        }
    differences = base - model
    indices = moving_block_indices(
        differences.size,
        block_length=block_length,
        resamples=resamples,
        seed=seed,
    )
    boot_diff = np.mean(differences[indices], axis=1)
    boot_base = np.mean(base[indices], axis=1)
    alpha = (1.0 - confidence) / 2.0
    relative = np.where(np.abs(boot_base) > 0.0, boot_diff / boot_base, np.nan)
    mean_diff = float(np.mean(differences))
    mean_base = float(np.mean(base))
    observed_relative = (
        float(mean_diff / mean_base) if abs(mean_base) > 0.0 else None
    )
    centered = differences - mean_diff
    centered_boot = np.mean(centered[indices], axis=1)
    p_value = float((1.0 + np.sum(centered_boot >= mean_diff)) / (resamples + 1.0))
    effective_blocks = differences.size / max(1, block_length)
    inconclusive = bool(
        differences.size < min_days or effective_blocks < min_days / max(1, block_length)
    )
    if differences.size < min_days:
        inconclusive = True
    sensitivity: dict[str, Any] = {}
    for candidate in sensitivity_blocks:
        if candidate == block_length:
            continue
        if candidate > differences.size:
            continue
        cand_indices = moving_block_indices(
            differences.size,
            block_length=int(candidate),
            resamples=resamples,
            seed=seed,
        )
        cand_boot = np.mean(differences[cand_indices], axis=1)
        sensitivity[str(int(candidate))] = {
            "mean_difference": float(np.mean(cand_boot)),
            "ci_low": float(np.quantile(cand_boot, alpha)),
            "ci_high": float(np.quantile(cand_boot, 1.0 - alpha)),
        }
    return {
        "n_days": int(differences.size),
        "mean_difference": mean_diff,
        "ci_low": float(np.quantile(boot_diff, alpha)),
        "ci_high": float(np.quantile(boot_diff, 1.0 - alpha)),
        "ci95_lower_positive": bool(np.quantile(boot_diff, alpha) > 0.0),
        "mean_relative_improvement": observed_relative,
        "relative_ci_low": (
            float(np.nanquantile(relative, alpha)) if np.any(np.isfinite(relative)) else None
        ),
        "relative_ci_high": (
            float(np.nanquantile(relative, 1.0 - alpha))
            if np.any(np.isfinite(relative))
            else None
        ),
        "p_value_one_sided": p_value,
        "block_length": int(block_length),
        "resamples": int(resamples),
        "seed": int(seed),
        "inconclusive": inconclusive,
        "reason": "insufficient_days" if differences.size < min_days else None,
        "sensitivity": sensitivity,
    }


def holm_correction(p_values: Mapping[str, float]) -> dict[str, dict[str, float | bool]]:
    """Holm-Bonferroni adjustment for a preregistered comparison family."""

    items = sorted(
        ((name, float(value)) for name, value in p_values.items()),
        key=lambda item: item[1],
    )
    m = len(items)
    adjusted: dict[str, dict[str, float | bool]] = {}
    running = 0.0
    for rank, (name, p_value) in enumerate(items):
        value = min(1.0, max(0.0, (m - rank) * p_value))
        running = max(running, value)
        adjusted[name] = {
            "p_value": p_value,
            "adjusted_p_value": min(1.0, running),
            "significant_0_05": bool(min(1.0, running) < 0.05),
        }
    return adjusted


__all__ = [
    "holm_correction",
    "moving_block_bootstrap_mean",
    "moving_block_indices",
    "paired_block_bootstrap",
]
