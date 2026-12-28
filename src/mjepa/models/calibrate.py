"""Empirical quantile residual calibration and probability temperature scaling."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)


def fit_quantile_corrections(
    y_true: Sequence[float],
    raw_quantiles: Mapping[float, Sequence[float]],
    *,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    min_rows: int = 1,
) -> dict[str, Any]:
    """Fit additive corrections q_tau += empirical tau-quantile(y - q_tau)."""

    y = np.asarray(y_true, dtype=np.float64)
    if y.size < min_rows or y.size == 0:
        return {
            "calibrated": False,
            "reason": "insufficient_calibration_rows",
            "rows": int(y.size),
            "corrections": {str(tau): 0.0 for tau in quantiles},
        }
    corrections: dict[str, float] = {}
    finite_mask = np.isfinite(y)
    for tau in quantiles:
        raw = np.asarray(raw_quantiles[tau], dtype=np.float64)
        if raw.shape != y.shape:
            raise ValueError("quantile prediction shape mismatch")
        mask = finite_mask & np.isfinite(raw)
        if not np.any(mask):
            corrections[str(tau)] = 0.0
            continue
        residuals = y[mask] - raw[mask]
        corrections[str(tau)] = float(
            np.quantile(residuals, float(tau), method="linear")
        )
    return {
        "calibrated": True,
        "reason": None,
        "rows": int(y.size),
        "corrections": corrections,
    }


def apply_quantile_corrections(
    raw_quantiles: Mapping[float, Sequence[float] | np.ndarray],
    corrections: Mapping[Any, float],
    *,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> dict[float, np.ndarray]:
    """Apply additive corrections then monotone-reorder quantile triplets."""

    correction_map = {str(key): float(value) for key, value in corrections.items()}
    corrected: list[np.ndarray] = []
    for tau in quantiles:
        raw = np.asarray(raw_quantiles[tau], dtype=np.float64)
        corr = correction_map.get(str(tau), correction_map.get(str(float(tau)), 0.0))
        corrected.append(raw + corr)
    stack = np.vstack(corrected)
    stack = np.sort(stack, axis=0)
    return {float(tau): stack[index] for index, tau in enumerate(quantiles)}


def softmax(logits: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    data = np.asarray(logits, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("logits must be 2D")
    shifted = data - np.max(data, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def temperature_scale(
    logits: Sequence[Sequence[float]] | np.ndarray, temperature: float
) -> np.ndarray:
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    data = np.asarray(logits, dtype=np.float64)
    return softmax(data / float(temperature))


def negative_log_likelihood(
    probabilities: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int] | np.ndarray,
) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or y.shape != (probs.shape[0],):
        raise ValueError("invalid probability/label shape")
    if np.any(y < 0) or np.any(y >= probs.shape[1]):
        raise ValueError("label out of range")
    clipped = np.clip(probs[np.arange(y.size), y], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


def fit_temperature_scaling(
    logits: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    minimum_temperature: float = 0.05,
    maximum_temperature: float = 5.0,
    grid_points: int = 200,
) -> dict[str, Any]:
    """Deterministic grid temperature scaling on calibration rows only."""

    data = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if data.ndim != 2 or y.shape != (data.shape[0],):
        raise ValueError("invalid logits/labels")
    if y.size == 0:
        return {
            "calibrated": False,
            "reason": "insufficient_calibration_rows",
            "temperature": 1.0,
            "rows": 0,
        }
    grid = np.linspace(minimum_temperature, maximum_temperature, grid_points)
    best_temp = 1.0
    best_nll = float("inf")
    for temperature in grid:
        probs = temperature_scale(data, float(temperature))
        nll = negative_log_likelihood(probs, y)
        if nll < best_nll:
            best_nll = nll
            best_temp = float(temperature)
    return {
        "calibrated": True,
        "reason": None,
        "temperature": best_temp,
        "nll": best_nll,
        "rows": int(y.size),
    }


__all__ = [
    "DEFAULT_QUANTILES",
    "apply_quantile_corrections",
    "fit_quantile_corrections",
    "fit_temperature_scaling",
    "negative_log_likelihood",
    "softmax",
    "temperature_scale",
]
