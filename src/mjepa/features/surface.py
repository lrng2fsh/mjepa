"""Fixed-grid masked option surface construction (doc 03)."""

from __future__ import annotations

import bisect
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from ..config import config_raw
from ..data.calendar import local_session_date
from ..types import LoadedConfig

RIGHTS: tuple[str, ...] = ("C", "P")
SURFACE_CHANNELS: tuple[str, ...] = (
    "mid_rel",
    "spread_rel",
    "iv",
    "delta",
    "gamma_scaled",
    "theta_daily_rel",
    "vega_rel",
    "rho_rel",
    "log_oi",
    "log_opt_volume",
    "log_bid_size",
    "log_ask_size",
    "log_quote_age",
    "log_cell_count",
    "iv_change",
    "log_mid_change",
)


@dataclass
class SurfaceResult:
    values: np.ndarray
    mask: np.ndarray
    cell_count: np.ndarray
    cell_quote_age_seconds: np.ndarray
    coverage: float
    invalid_reasons: dict[str, int] = field(default_factory=dict)
    surface_hash: str = ""

    def __post_init__(self) -> None:
        if self.values.shape != (2, 16, 8, 16):
            raise ValueError("surface values must have shape [2,16,8,16]")
        if self.mask.shape != (2, 16, 8, 16):
            raise ValueError("surface mask must have shape [2,16,8,16]")
        if self.cell_count.shape != (2, 16, 8):
            raise ValueError("cell_count must have shape [2,16,8]")


def _surface_params(config: LoadedConfig | Mapping[str, Any]) -> dict[str, Any]:
    raw = config_raw(config) if isinstance(config, LoadedConfig) else config
    surface = raw.get("surface") if isinstance(raw, Mapping) else None
    if not isinstance(surface, Mapping):
        raise ValueError("config surface section missing")
    return dict(surface)


def moneyness_bin(x: float, edges: Sequence[float]) -> int | None:
    if not math.isfinite(x) or x < edges[0] or x > edges[-1]:
        return None
    if x == edges[-1]:
        return len(edges) - 2
    position = bisect.bisect_right(edges, x) - 1
    if position < 0 or position >= len(edges) - 1:
        return None
    return position


def tte_bin(tte_days: float, edges: Sequence[float]) -> int | None:
    if not math.isfinite(tte_days) or tte_days < edges[0] or tte_days > edges[-1]:
        return None
    if tte_days == edges[-1]:
        return len(edges) - 2
    position = bisect.bisect_right(edges, tte_days) - 1
    if position < 0 or position >= len(edges) - 1:
        return None
    return position


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _median(values: list[float]) -> float:
    if len(values) == 1:
        return float(values[0])
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _empty_result(reason: str) -> SurfaceResult:
    values = np.zeros((2, 16, 8, 16), dtype=np.float64)
    mask = np.zeros((2, 16, 8, 16), dtype=bool)
    cell_count = np.zeros((2, 16, 8), dtype=np.int32)
    ages = np.full((2, 16, 8), np.nan, dtype=np.float64)
    digest = hashlib.sha256(
        values.astype("<f4").tobytes() + mask.astype("uint8").tobytes()
    ).hexdigest()
    return SurfaceResult(
        values=values,
        mask=mask,
        cell_count=cell_count,
        cell_quote_age_seconds=ages,
        coverage=0.0,
        invalid_reasons={reason: 1},
        surface_hash=digest,
    )


def build_surface(
    snapshot: Mapping[str, Any],
    instruments: Mapping[str, Mapping[str, Any]],
    config: LoadedConfig | Mapping[str, Any],
    *,
    previous_state: Mapping[str, Mapping[str, float | None]] | None = None,
    universe_known: bool = True,
    spot_override: float | None = None,
) -> tuple[SurfaceResult, dict[str, dict[str, float | None]]]:
    """Build unnormalized masked surface and next previous-grid state from a snapshot."""

    params = _surface_params(config)
    edges_m = [float(x) for x in params["moneyness_edges"]]
    edges_e = [float(x) for x in params["tte_days_edges"]]
    channels = list(params["channels"])
    if channels != list(SURFACE_CHANNELS):
        raise ValueError("surface channel order does not match normative v1")
    decision_ts = snapshot.get("decision_ts")
    session_date = snapshot.get("session_date")
    if not isinstance(decision_ts, datetime) or not isinstance(session_date, str):
        return _empty_result("invalid_snapshot_time"), {}
    bar = snapshot.get("underlying_bar")
    spot: float | None = None
    if spot_override is not None:
        spot = _finite(spot_override)
    if spot is None and isinstance(bar, Mapping):
        close = bar.get("close")
        spot = _finite(close)
        if spot is not None and spot <= 0.0:
            spot = None
    quotes: Mapping[str, Mapping[str, Any]] = snapshot.get("quotes") or {}
    greeks: Mapping[str, Mapping[str, Any]] = snapshot.get("greeks") or {}
    oi_map: Mapping[str, Mapping[str, Any]] = snapshot.get("open_interest") or {}
    if spot is None:
        candidates = [
            _finite(row.get("underlying_spot"))
            for row in greeks.values()
            if isinstance(row, Mapping)
        ]
        valid_spots = [value for value in candidates if value is not None and value > 0]
        if valid_spots:
            spot = float(np.median(np.asarray(valid_spots, dtype=np.float64)))
    if spot is None or spot <= 0.0:
        return _empty_result("missing_underlying_spot"), {}

    reasons: dict[str, int] = {}
    cell_count_grid = np.zeros((2, 16, 8), dtype=np.int32)
    cell_age_lists: dict[tuple[int, int, int], list[float]] = {}

    def record_reason(reason: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1

    # Count active standard contracts per cell for channel 13 from metadata.
    for _, metadata in instruments.items():
        if not isinstance(metadata, Mapping):
            continue
        if metadata.get("asset_id") not in {None, snapshot.get("asset_id")}:
            continue
        if metadata.get("standard_only") is False:
            record_reason("non_standard_instrument")
            continue
        if metadata.get("exercise_style") not in {None, "european"}:
            record_reason("unsupported_exercise_style")
            continue
        right = metadata.get("right")
        strike_mills = metadata.get("strike_mills")
        expiry_ts = metadata.get("expiry_ts")
        if right not in RIGHTS or not isinstance(strike_mills, int) or not isinstance(
            expiry_ts, datetime
        ):
            continue
        if expiry_ts <= decision_ts:
            record_reason("expired_instrument")
            continue
        if local_session_date(expiry_ts).isoformat() == session_date:
            record_reason("zero_dte_excluded")
            continue
        effective_from = metadata.get("effective_from")
        effective_to = metadata.get("effective_to")
        if isinstance(effective_from, datetime) and effective_from > decision_ts:
            record_reason("future_instrument")
            continue
        if isinstance(effective_to, datetime) and effective_to <= decision_ts:
            record_reason("expired_instrument")
            continue
        tte_days = (expiry_ts - decision_ts).total_seconds() / 86_400.0
        strike = float(strike_mills) / 1000.0
        if strike <= 0.0:
            continue
        moneyness = math.log(strike / spot)
        m_idx = moneyness_bin(moneyness, edges_m)
        e_idx = tte_bin(tte_days, edges_e)
        if m_idx is None or e_idx is None:
            record_reason("out_of_range_contract")
            continue
        r_idx = RIGHTS.index(str(right))
        cell_count_grid[r_idx, m_idx, e_idx] += 1

    prev = previous_state or {}
    processed_ids = set(quotes) | set(greeks) | set(oi_map)
    channel_cells: dict[tuple[int, int, int, int], list[float]] = {}
    new_state: dict[str, dict[str, float | None]] = {}
    for instrument_id in sorted(processed_ids):
        meta = instruments.get(instrument_id)
        if not isinstance(meta, Mapping):
            continue
        if meta.get("asset_id") not in {None, snapshot.get("asset_id")}:
            continue
        if meta.get("standard_only") is False:
            continue
        if meta.get("exercise_style") not in {None, "european"}:
            continue
        right = meta.get("right")
        strike_mills = meta.get("strike_mills")
        expiry_ts = meta.get("expiry_ts")
        if right not in RIGHTS or not isinstance(strike_mills, int) or not isinstance(
            expiry_ts, datetime
        ):
            continue
        if expiry_ts <= decision_ts:
            continue
        if local_session_date(expiry_ts).isoformat() == session_date:
            continue
        tte_days = (expiry_ts - decision_ts).total_seconds() / 86_400.0
        strike = float(strike_mills) / 1000.0
        if strike <= 0.0:
            continue
        moneyness = math.log(strike / spot)
        m_idx = moneyness_bin(moneyness, edges_m)
        e_idx = tte_bin(tte_days, edges_e)
        if m_idx is None or e_idx is None:
            continue
        r_idx = RIGHTS.index(str(right))
        cell = (r_idx, m_idx, e_idx)
        quote_row = quotes.get(instrument_id)
        greek_row = greeks.get(instrument_id)
        oi_row = oi_map.get(instrument_id)
        current_iv = None
        current_mid = None

        def add(
            channel: int,
            value: float | None,
            cell_key: tuple[int, int, int] = cell,
        ) -> None:
            if value is not None and math.isfinite(value):
                channel_cells.setdefault((*cell_key, channel), []).append(float(value))

        quote_valid = bool(
            isinstance(quote_row, Mapping) and quote_row.get("valid_quote") is True
        )
        bid = _finite(quote_row.get("bid")) if isinstance(quote_row, Mapping) else None
        ask = _finite(quote_row.get("ask")) if isinstance(quote_row, Mapping) else None
        if (
            quote_valid
            and bid is not None
            and ask is not None
            and bid >= 0.0
            and ask > 0.0
            and ask >= bid
        ):
            mid = 0.5 * (bid + ask)
            if mid > 0.0:
                current_mid = mid
                add(0, mid / spot)
                add(1, (ask - bid) / mid)
        if isinstance(quote_row, Mapping):
            age = _finite(quote_row.get("quote_age_seconds"))
            if age is not None and age >= 0.0:
                add(12, math.log1p(age))
                cell_age_lists.setdefault(cell, []).append(age)
            bid_size = _finite(quote_row.get("bid_size"))
            if bid_size is not None and bid_size >= 0.0:
                add(10, math.log1p(bid_size))
            ask_size = _finite(quote_row.get("ask_size"))
            if ask_size is not None and ask_size >= 0.0:
                add(11, math.log1p(ask_size))
            option_volume = _finite(quote_row.get("option_volume"))
            if option_volume is not None and option_volume >= 0.0:
                add(9, math.log1p(option_volume))

        greeks_valid = bool(
            isinstance(greek_row, Mapping) and greek_row.get("valid_greeks") is True
        )
        if greeks_valid and isinstance(greek_row, Mapping):
            iv = _finite(greek_row.get("IV"))
            delta = _finite(greek_row.get("delta"))
            gamma = _finite(greek_row.get("gamma"))
            theta = _finite(greek_row.get("theta"))
            vega = _finite(greek_row.get("vega"))
            rho = _finite(greek_row.get("rho"))
            if iv is not None and iv > 0.0:
                current_iv = iv
                add(2, iv)
            if delta is not None:
                add(3, delta)
            if gamma is not None:
                add(4, spot * gamma)
            if theta is not None:
                add(5, theta / (365.0 * spot))
            if vega is not None:
                add(6, vega / spot)
            if rho is not None:
                add(7, rho / spot)

        if isinstance(oi_row, Mapping) and oi_row.get("oi_available") is True:
            oi_value = _finite(oi_row.get("open_interest"))
            if oi_value is not None and oi_value >= 0.0:
                add(8, math.log1p(oi_value))

        prev_row = prev.get(instrument_id) if isinstance(prev, Mapping) else None
        if isinstance(prev_row, Mapping):
            prev_iv = _finite(prev_row.get("iv"))
            prev_mid = _finite(prev_row.get("mid"))
            if current_iv is not None and prev_iv is not None:
                add(14, current_iv - prev_iv)
            if current_mid is not None and prev_mid is not None and prev_mid > 0.0:
                add(15, math.log(current_mid / prev_mid))
        new_state[instrument_id] = {"iv": current_iv, "mid": current_mid}

    values = np.zeros((2, 16, 8, 16), dtype=np.float64)
    mask = np.zeros((2, 16, 8, 16), dtype=bool)
    for r_idx in range(2):
        for m_idx in range(16):
            for e_idx in range(8):
                for channel in range(16):
                    if channel == 13:
                        if universe_known:
                            values[r_idx, m_idx, e_idx, channel] = math.log1p(
                                int(cell_count_grid[r_idx, m_idx, e_idx])
                            )
                            mask[r_idx, m_idx, e_idx, channel] = True
                        continue
                    cell_values_list = channel_cells.get(
                        (r_idx, m_idx, e_idx, channel), []
                    )
                    if cell_values_list:
                        values[r_idx, m_idx, e_idx, channel] = _median(
                            cell_values_list
                        )
                        mask[r_idx, m_idx, e_idx, channel] = True
    ages = np.full((2, 16, 8), np.nan, dtype=np.float64)
    for r_idx in range(2):
        for m_idx in range(16):
            for e_idx in range(8):
                age_values = cell_age_lists.get((r_idx, m_idx, e_idx), [])
                if age_values:
                    ages[r_idx, m_idx, e_idx] = _median(age_values)
    valid_iv_quote = int(
        np.sum(mask[:, :, :, 0] & mask[:, :, :, 2])
    )
    coverage = valid_iv_quote / float(2 * 16 * 8)
    digest = hashlib.sha256(
        values.astype("<f4").tobytes() + mask.astype("uint8").tobytes()
    ).hexdigest()
    return (
        SurfaceResult(
            values=values,
            mask=mask,
            cell_count=cell_count_grid,
            cell_quote_age_seconds=ages,
            coverage=coverage,
            invalid_reasons=reasons,
            surface_hash=digest,
        ),
        new_state,
    )


def surface_meets_primary_coverage(result: SurfaceResult, min_coverage: float) -> bool:
    return result.coverage >= float(min_coverage)


__all__ = [
    "RIGHTS",
    "SURFACE_CHANNELS",
    "SurfaceResult",
    "build_surface",
    "moneyness_bin",
    "surface_meets_primary_coverage",
    "tte_bin",
]
