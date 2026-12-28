"""Quantile scoring, daily equal-asset aggregation, calibration and report metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np


def pinball_loss(y: float, q: float, tau: float) -> float:
    if not (0.0 < tau < 1.0):
        raise ValueError("tau must be in (0,1)")
    residual = float(y) - float(q)
    return max(float(tau) * residual, (float(tau) - 1.0) * residual)


def quantile_loss(
    y: float,
    q10: float,
    q50: float,
    q90: float,
    *,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> float:
    predictions = (q10, q50, q90)
    if len(quantiles) != 3:
        raise ValueError("expected three quantiles")
    return float(
        np.mean(
            [pinball_loss(y, q, tau) for q, tau in zip(predictions, quantiles, strict=True)]
        )
    )


def quantile_loss_vector(
    y: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    *,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.float64)
    losses = []
    for prediction, tau in zip((q10, q50, q90), quantiles, strict=True):
        q = np.asarray(prediction, dtype=np.float64)
        residual = y_arr - q
        losses.append(np.maximum(tau * residual, (tau - 1.0) * residual))
    return np.mean(np.vstack(losses), axis=0)


def _day_key(value: Any) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)[:10]


def aggregate_daily_asset_equal(
    rows: Sequence[Mapping[str, Any]],
    *,
    prediction_prefix: str = "",
    target_key: str = "Y_H",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> dict[str, Any]:
    """Compute equal-asset-within-day then equal-day pinball loss."""

    per_asset_day: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        y = row.get(target_key)
        q10 = row.get(f"{prediction_prefix}q10")
        q50 = row.get(f"{prediction_prefix}q50")
        q90 = row.get(f"{prediction_prefix}q90")
        values = (y, q10, q50, q90)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in values
        ):
            continue
        asset = str(row["asset_id"])
        day = _day_key(row.get("decision_ts", row.get("t")))
        loss = quantile_loss(
            float(y),  # type: ignore[arg-type]
            float(q10),  # type: ignore[arg-type]
            float(q50),  # type: ignore[arg-type]
            float(q90),  # type: ignore[arg-type]
            quantiles=quantiles,
        )
        per_asset_day.setdefault((asset, day), []).append(loss)
    if not per_asset_day:
        return {
            "loss": None,
            "daily": [],
            "asset_day_count": 0,
            "day_count": 0,
            "row_count": 0,
        }
    asset_day_loss = {
        key: float(np.mean(values)) for key, values in per_asset_day.items()
    }
    day_losses: dict[str, list[float]] = {}
    for (asset, day), loss in asset_day_loss.items():
        del asset
        day_losses.setdefault(day, []).append(loss)
    daily = [
        {"day": day, "loss": float(np.mean(day_losses[day]))}
        for day in sorted(day_losses)
    ]
    return {
        "loss": float(np.mean([row["loss"] for row in daily])),
        "daily": daily,
        "asset_day_count": len(asset_day_loss),
        "day_count": len(daily),
        "row_count": sum(len(values) for values in per_asset_day.values()),
    }


def interval_coverage(
    y_true: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if y.shape != lo.shape or y.shape != hi.shape:
        raise ValueError("coverage input shapes must match")
    mask = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return 0.0
    return float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask])))


def interval_width(lower: Sequence[float], upper: Sequence[float]) -> float:
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    mask = np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return 0.0
    return float(np.mean(hi[mask] - lo[mask]))


def binary_brier_score(y_true: Sequence[int], probabilities: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError("brier inputs must match")
    if y.size == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def binary_log_loss(y_true: Sequence[int], probabilities: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    if y.shape != p.shape:
        raise ValueError("log loss inputs must match")
    if y.size == 0:
        return 0.0
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def expected_calibration_error(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    *,
    bins: int = 10,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError("ECE inputs must match")
    if bins <= 0:
        raise ValueError("bins must be positive")
    if y.size == 0:
        return {"ece": 0.0, "bins": [], "count": 0}
    numeric = np.clip(p, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_entries: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (numeric >= lower) & (numeric <= upper)
        else:
            mask = (numeric >= lower) & (numeric < upper)
        count = int(np.sum(mask))
        if count == 0:
            bin_entries.append({"lower": float(lower), "upper": float(upper), "count": 0})
            continue
        confidence = float(np.mean(numeric[mask]))
        accuracy = float(np.mean(y[mask]))
        gap = abs(accuracy - confidence)
        ece += (count / y.size) * gap
        bin_entries.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": count,
                "confidence": confidence,
                "accuracy": accuracy,
            }
        )
    return {"ece": float(ece), "bins": bin_entries, "count": int(y.size)}


def directional_accuracy(
    returns: Sequence[float], direction_probability: Sequence[float]
) -> float:
    r = np.asarray(returns, dtype=np.float64)
    p = np.asarray(direction_probability, dtype=np.float64)
    if r.shape != p.shape:
        raise ValueError("direction inputs must match")
    if r.size == 0:
        return 0.0
    predicted = p >= 0.5
    actual = r > 0.0
    return float(np.mean(predicted == actual))


__all__ = [
    "aggregate_daily_asset_equal",
    "binary_brier_score",
    "binary_log_loss",
    "directional_accuracy",
    "expected_calibration_error",
    "interval_coverage",
    "interval_width",
    "pinball_loss",
    "quantile_loss",
    "quantile_loss_vector",
]
