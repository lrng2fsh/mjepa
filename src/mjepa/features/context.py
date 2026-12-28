"""Causal 12-channel underlying context vector (doc 03)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ..data.calendar import session_bounds_open_close
from ..data.schemas import parse_utc

CONTEXT_CHANNELS: tuple[str, ...] = (
    "r1",
    "r3",
    "r6",
    "rv12",
    "log_volume",
    "mean_log_volume12",
    "range_rel",
    "body_rel",
    "session_fraction",
    "session_sin",
    "session_cos",
    "known_earnings_days",
)


@dataclass(frozen=True)
class ContextVector:
    values: np.ndarray
    mask: np.ndarray
    session_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.values.shape != (len(CONTEXT_CHANNELS),):
            raise ValueError("context values must have shape (12,)")
        if self.mask.shape != (len(CONTEXT_CHANNELS),):
            raise ValueError("context mask must have shape (12,)")


def compute_context(
    bar_rows: Sequence[Mapping[str, Any]],
    decision_ts: str | datetime,
    *,
    session_date: str,
    interval_minutes: int = 5,
    known_earnings_days: float | None = None,
) -> ContextVector:
    """Compute context at decision_ts using only same-session available bars <= t."""

    target_ts = parse_utc(decision_ts)
    step = timedelta(minutes=interval_minutes)
    by_ts: dict[datetime, Mapping[str, Any]] = {}
    for raw in bar_rows:
        if raw.get("session_date") not in {None, session_date}:
            continue
        event_ts = raw.get("event_ts")
        available_ts = raw.get("available_ts")
        if not isinstance(event_ts, datetime) or not isinstance(available_ts, datetime):
            continue
        if event_ts > target_ts or available_ts > target_ts:
            continue
        by_ts[event_ts] = raw

    values = np.zeros(len(CONTEXT_CHANNELS), dtype=np.float64)
    mask = np.zeros(len(CONTEXT_CHANNELS), dtype=bool)

    def close_at(ts: datetime) -> float | None:
        row = by_ts.get(ts)
        if row is None:
            return None
        value = row.get("close")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            return None
        return number

    current_close = close_at(target_ts)
    if current_close is not None:
        for lag, idx in ((1, 0), (3, 1), (6, 2)):
            prior = close_at(target_ts - step * lag)
            if prior is not None:
                values[idx] = math.log(current_close / prior)
                mask[idx] = True
        closes = [close_at(target_ts - step * lag) for lag in range(0, 13)]
        if all(value is not None for value in closes):
            numeric = [float(value) for value in closes if value is not None]
            returns = [
                math.log(numeric[index] / numeric[index + 1])
                for index in range(12)
            ]
            values[3] = float(sum(ret * ret for ret in returns))
            mask[3] = True
        current_row = by_ts.get(target_ts)
        if current_row is not None:
            volume = current_row.get("volume")
            if isinstance(volume, (int, float)) and not isinstance(volume, bool) and volume >= 0:
                values[4] = math.log1p(float(volume))
                mask[4] = True
            volumes: list[float] = []
            for lag in range(12):
                row = by_ts.get(target_ts - step * lag)
                if row is None or not isinstance(row.get("volume"), (int, float)):
                    volumes = []
                    break
                volume_value = row["volume"]
                if isinstance(volume_value, bool) or volume_value < 0:
                    volumes = []
                    break
                volumes.append(math.log1p(float(volume_value)))
            if len(volumes) == 12:
                values[5] = float(sum(volumes) / len(volumes))
                mask[5] = True
            open_price = current_row.get("open")
            high = current_row.get("high")
            low = current_row.get("low")
            close_price = current_row.get("close")
            if all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in (open_price, high, low, close_price)
            ):
                open_val = float(open_price)  # type: ignore[arg-type]
                high_val = float(high)  # type: ignore[arg-type]
                low_val = float(low)  # type: ignore[arg-type]
                close_val = float(close_price)  # type: ignore[arg-type]
                if close_val > 0 and open_val > 0:
                    values[6] = (high_val - low_val) / close_val
                    mask[6] = True
                    values[7] = (close_val - open_val) / open_val
                    mask[7] = True

    try:
        open_ts, close_ts = session_bounds_open_close(session_date)
        total = (close_ts - open_ts).total_seconds()
        if total > 0:
            fraction = (target_ts - open_ts).total_seconds() / total
            if 0.0 <= fraction <= 1.0:
                values[8] = fraction
                mask[8] = True
                values[9] = math.sin(2.0 * math.pi * fraction)
                mask[9] = True
                values[10] = math.cos(2.0 * math.pi * fraction)
                mask[10] = True
    except ValueError:
        pass

    if known_earnings_days is not None and math.isfinite(float(known_earnings_days)):
        values[11] = float(known_earnings_days)
        mask[11] = True
    else:
        values[11] = 0.0
        mask[11] = False

    return ContextVector(
        values=values.astype(np.float64),
        mask=mask,
        session_fraction=float(values[8]) if mask[8] else None,
    )


__all__ = ["CONTEXT_CHANNELS", "ContextVector", "compute_context"]
