"""Deterministic SYN_A/B/C synthetic market fixtures.

This module intentionally contains only synthetic data and a small private
Black-Scholes implementation for fixture generation and golden checks. The
canonical option/Greek implementation arrives in M03.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import tempfile
from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np

from .config import config_raw
from .exceptions import BudgetError, ValidationError
from .provenance import (
    canonical_json_bytes,
    canonical_json_sha256,
    canonical_json_text,
    sha256_bytes,
)
from .types import (
    SYNTHETIC_ASSETS,
    SYNTHETIC_RIGHTS_SCOPE,
    SYNTHETIC_SCHEMA_VERSION,
    SYNTHETIC_SOURCE_ID,
    SYNTHETIC_SOURCE_REVISION,
    SYNTHETIC_START_DATE,
    LoadedConfig,
    SyntheticGenerationResult,
    SyntheticMode,
)

MAX_SESSIONS = 160
GENERATOR_VERSION = "1.0.0"
GENERATOR_NAME = "mjepa-synthetic"
SCHEMA_VERSION = "1.0"
INTERVAL_MINUTES = 5
DEFAULT_RATE = 0.04
DEFAULT_DIVIDEND_YIELD = 0.01
SECONDS_PER_YEAR = 31_536_000.0  # ACT/365F
NY_ZONE = ZoneInfo("America/New_York")

STRIKE_LOG_OFFSETS = (-0.08, -0.04, 0.0, 0.03, 0.07)
EXPIRY_GRID_FIRST_OFFSET_DAYS = 1
EXPIRY_GRID_STEP_DAYS = 14
LISTING_LEAD_DAYS = 45
OUTPUT_FILE_NAMES = (
    "underlying_bars.jsonl",
    "option_quotes.jsonl",
    "leakage_sentinel.jsonl",
    "events.jsonl",
    "manifest.json",
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_scholes(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
    right: str,
) -> dict[str, float]:
    """Analytic European Black-Scholes price and first-order Greeks (private M00 helper).

    Units: price per share, delta dV/dS, gamma d²V/dS², vega per 1.0 absolute
    volatility, theta annual -dV/dT, rho per 1.0 absolute rate.
    """

    if not all(math.isfinite(x) for x in (spot, strike, tte_years, rate, dividend_yield, vol)):
        raise ValueError("Black-Scholes inputs must be finite")
    if spot <= 0.0 or strike <= 0.0 or tte_years <= 0.0 or vol <= 0.0:
        raise ValueError("Black-Scholes requires positive spot, strike, TTE and volatility")
    if right not in {"C", "P"}:
        raise ValueError("right must be 'C' or 'P'")
    sqrt_t = math.sqrt(tte_years)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * vol * vol) * tte_years
    ) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc_q = math.exp(-dividend_yield * tte_years)
    disc_r = math.exp(-rate * tte_years)
    phi = _norm_pdf(d1)
    gamma = disc_q * phi / (spot * vol * sqrt_t)
    vega = spot * disc_q * phi * sqrt_t
    if right == "C":
        price = spot * disc_q * _norm_cdf(d1) - strike * disc_r * _norm_cdf(d2)
        delta = disc_q * _norm_cdf(d1)
        theta = (
            -spot * disc_q * phi * vol / (2.0 * sqrt_t)
            - rate * strike * disc_r * _norm_cdf(d2)
            + dividend_yield * spot * disc_q * _norm_cdf(d1)
        )
        rho = strike * tte_years * disc_r * _norm_cdf(d2)
    else:
        price = strike * disc_r * _norm_cdf(-d2) - spot * disc_q * _norm_cdf(-d1)
        delta = disc_q * (_norm_cdf(d1) - 1.0)
        theta = (
            -spot * disc_q * phi * vol / (2.0 * sqrt_t)
            + rate * strike * disc_r * _norm_cdf(-d2)
            - dividend_yield * spot * disc_q * _norm_cdf(-d1)
        )
        rho = -strike * tte_years * disc_r * _norm_cdf(-d2)
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def bs_price(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
    right: str,
) -> float:
    """Convenience wrapper used by callers and tests."""

    return black_scholes(spot, strike, tte_years, rate, dividend_yield, vol, right)["price"]


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_utc_datetime(value: Any) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if not isinstance(value, datetime):
        raise RuntimeError(f"calendar returned unexpected timestamp type: {type(value)!r}")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _session_schedule(
    sessions: int, start_date: str = SYNTHETIC_START_DATE
) -> list[dict[str, Any]]:
    if not isinstance(sessions, int) or isinstance(sessions, bool):
        raise ValidationError("sessions must be an integer")
    if sessions < 1 or sessions > MAX_SESSIONS:
        raise ValidationError(f"sessions must be between 1 and {MAX_SESSIONS}")
    try:
        from exchange_calendars import get_calendar
    except Exception as exc:  # pragma: no cover - dependency should be present
        raise RuntimeError(f"exchange_calendars is required for the calendar: {exc}") from exc
    calendar = get_calendar("XNYS")
    # Small bounded window; the first `sessions` valid sessions are selected.
    index = calendar.sessions_in_range(start_date, "2026-12-31")[:sessions]
    if len(index) < sessions:  # pragma: no cover - defensive
        raise RuntimeError("calendar did not return enough sessions")
    out: list[dict[str, Any]] = []
    for session_index, session_ts in enumerate(index):
        open_ts = _to_utc_datetime(calendar.session_open(session_ts))
        close_ts = _to_utc_datetime(calendar.session_close(session_ts))
        duration_seconds = int((close_ts - open_ts).total_seconds())
        if duration_seconds <= 0 or duration_seconds % (INTERVAL_MINUTES * 60) != 0:
            raise RuntimeError("unexpected synthetic session duration")
        num_bars = duration_seconds // (INTERVAL_MINUTES * 60)
        session_date = open_ts.astimezone(NY_ZONE).date()
        out.append(
            {
                "session_index": session_index,
                "session_date": session_date.isoformat(),
                "session_date_obj": session_date,
                "open_dt": open_ts,
                "close_dt": close_ts,
                "open_ts": _iso_z(open_ts),
                "close_ts": _iso_z(close_ts),
                "num_bars": num_bars,
                "is_early_close": num_bars < 78,
            }
        )
    return out


def _mix(*parts: int) -> int:
    x = 0x9E3779B9
    for part in parts:
        x ^= (part + 0x9E3779B9 + ((x << 6) & 0xFFFFFFFF) + (x >> 2)) & 0xFFFFFFFF
        x &= 0xFFFFFFFF
    return x


def _money(value: float, digits: int = 6) -> float:
    return float(round(value, digits))


def _generate_bars_for_asset(
    *,
    asset_id: str,
    asset_index: int,
    schedule: list[dict[str, Any]],
    mode: SyntheticMode,
    seed: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    prev_close = 100.0 * (1.0 + 0.15 * asset_index)
    pressure = 0.15
    base_vol = 0.0025 + 0.0004 * asset_index
    for session in schedule:
        session_index = int(session["session_index"])
        session_date = str(session["session_date"])
        session_date_obj = session.get("session_date_obj") or date.fromisoformat(session_date)
        open_dt: datetime = session["open_dt"]
        num_bars = int(session["num_bars"])
        # Raw (unadjusted) synthetic split event in longer optional generations.
        if asset_id == "SYN_B" and session_index == 20:
            prev_close *= 0.5
        for bar_index in range(num_bars):
            p_used = pressure
            if mode == "signal":
                sigma = base_vol * (1.0 + 3.0 * p_used)
            else:
                sigma = base_vol
            ret = float(rng.standard_normal()) * sigma
            bar_start_dt = open_dt + timedelta(minutes=INTERVAL_MINUTES * bar_index)
            bar_end_dt = bar_start_dt + timedelta(minutes=INTERVAL_MINUTES)
            open_price = prev_close
            close_price = open_price * math.exp(ret)
            wick_scale = 0.0006 * (1.0 + (2.0 * p_used if mode == "signal" else 0.0))
            high = max(open_price, close_price) * (
                1.0 + abs(float(rng.standard_normal())) * wick_scale
            )
            low = min(open_price, close_price) * (
                1.0 - abs(float(rng.standard_normal())) * wick_scale
            )
            low = max(low, 0.01)
            volume_scale = 1.0 + (1.5 * p_used if mode == "signal" else 0.0)
            volume = int(
                round(
                    10_000.0
                    * volume_scale
                    * (1.0 + 4.0 * abs(float(rng.standard_normal())))
                )
            )
            # Pressure is observed at this bar's close and only affects later bars.
            pressure = float(
                np.clip(0.80 * pressure + 0.20 * abs(float(rng.standard_normal())), 0.0, 1.0)
            )
            event_ts = _iso_z(bar_end_dt)
            session_fraction = (bar_index + 1) / num_bars
            bar = {
                "schema_version": SYNTHETIC_SCHEMA_VERSION,
                "source_id": SYNTHETIC_SOURCE_ID,
                "source_revision": SYNTHETIC_SOURCE_REVISION,
                "synthetic": True,
                "rights_scope_id": SYNTHETIC_RIGHTS_SCOPE,
                "generator_mode": mode,
                "asset_id": asset_id,
                "session_date": session_date,
                "session_index": session_index,
                "bar_index": bar_index,
                "session_bars": num_bars,
                "is_early_close": bool(session["is_early_close"]),
                "bar_start_ts": _iso_z(bar_start_dt),
                "bar_end_ts": _iso_z(bar_end_dt),
                "event_ts": event_ts,
                "available_ts": event_ts,
                "ingest_ts": event_ts,
                "ingest_batch_id": f"synthetic-{seed}-{mode}-{session_index}",
                "quality_flags": 0,
                "open": _money(open_price),
                "high": _money(high),
                "low": _money(low),
                "close": _money(close_price),
                "volume": volume,
                "vol_pressure": _money(pressure),
                "session_fraction": _money(session_fraction),
                "vol_regime": "high" if pressure > 0.6 else "base",
            }
            bars.append(
                {
                    "row": bar,
                    "event_dt": bar_end_dt,
                    "session_date": session_date_obj,
                    "session_index": session_index,
                    "bar_index": bar_index,
                    "close": _money(close_price),
                    "vol_pressure": _money(pressure),
                    "num_bars": num_bars,
                }
            )
            prev_close = _money(close_price)
    return bars


def _option_listings_for_asset(
    *,
    asset_index: int,
    bars: list[dict[str, Any]],
    schedule: list[dict[str, Any]],
    config: LoadedConfig,
    seed: int,
) -> list[dict[str, Any]]:
    """Build fixed-expiry, fixed-strike listing periods for one synthetic asset."""

    raw = config_raw(config)
    surface = raw["surface"]
    assert isinstance(surface, dict)
    max_tte_days = float(surface["tte_days_edges"][-1])
    session_dates = [date.fromisoformat(str(session["session_date"])) for session in schedule]
    first_session_date = session_dates[0]
    last_session_date = session_dates[-1]
    first_close_by_date: dict[date, float] = {}
    for bar in bars:
        session_date = bar["session_date"]
        if isinstance(session_date, date) and session_date not in first_close_by_date:
            first_close_by_date[session_date] = float(bar["close"])

    max_expiry_date = last_session_date + timedelta(days=int(math.ceil(max_tte_days)))
    listings: list[dict[str, Any]] = []
    expiry_date = first_session_date + timedelta(days=EXPIRY_GRID_FIRST_OFFSET_DAYS)
    expiry_index = 0
    while expiry_date <= max_expiry_date:
        listing_threshold = expiry_date - timedelta(days=LISTING_LEAD_DAYS)
        target = max(listing_threshold, first_session_date)
        listing_session_date = next(
            (session_date for session_date in session_dates if session_date >= target),
            None,
        )
        if listing_session_date is not None and listing_session_date <= last_session_date:
            reference_spot = first_close_by_date.get(listing_session_date)
            if reference_spot is None:
                raise RuntimeError("missing reference bar for synthetic option listing")
            strikes: list[tuple[float, int]] = []
            for strike_index, log_offset in enumerate(STRIKE_LOG_OFFSETS):
                jitter = (
                    (_mix(seed, asset_index, expiry_index, strike_index) % 7) - 3
                ) * 0.003
                strike = max(0.5, round(reference_spot * math.exp(log_offset + jitter), 2))
                strikes.append((strike, int(round(strike * 1000.0))))
            expiry_dt = datetime.combine(
                expiry_date, time(16, 0), tzinfo=NY_ZONE
            ).astimezone(UTC)
            listings.append(
                {
                    "expiry_index": expiry_index,
                    "expiry_date": expiry_date,
                    "expiry_dt": expiry_dt,
                    "listing_session_date": listing_session_date,
                    "strikes": strikes,
                }
            )
        expiry_index += 1
        expiry_date += timedelta(days=EXPIRY_GRID_STEP_DAYS)
    return listings


def _option_rows(
    *,
    bars_by_asset: dict[str, list[dict[str, Any]]],
    schedule: list[dict[str, Any]],
    config: LoadedConfig,
    mode: SyntheticMode,
    seed: int,
) -> Iterator[dict[str, Any]]:
    raw = config_raw(config)
    data = raw["data"]
    surface = raw["surface"]
    assert isinstance(data, dict)
    assert isinstance(surface, dict)
    multiplier = int(data["standard_multiplier"])
    max_tte_days = float(surface["tte_days_edges"][-1])
    for asset_index, asset_id in enumerate(SYNTHETIC_ASSETS):
        bars = bars_by_asset[asset_id]
        listings = _option_listings_for_asset(
            asset_index=asset_index,
            bars=bars,
            schedule=schedule,
            config=config,
            seed=seed,
        )
        for bar in bars:
            spot = float(bar["close"])
            event_dt: datetime = bar["event_dt"]
            session_date: date = bar["session_date"]
            session_index = int(bar["session_index"])
            bar_index = int(bar["bar_index"])
            event_ts = _iso_z(event_dt)
            session_open_iso = str(schedule[session_index]["open_ts"])
            previous_session_date = (
                str(schedule[session_index - 1]["session_date"]) if session_index > 0 else None
            )
            pressure = float(bar["vol_pressure"])
            for listing in listings:
                listing_session_date: date = listing["listing_session_date"]
                if session_date < listing_session_date:
                    continue
                expiry_date: date = listing["expiry_date"]
                expiry_dt: datetime = listing["expiry_dt"]
                tte_seconds = (expiry_dt - event_dt).total_seconds()
                if tte_seconds <= 0.0:
                    continue
                tte_days = tte_seconds / 86_400.0
                if tte_days > max_tte_days:
                    continue
                tte_years = tte_seconds / SECONDS_PER_YEAR
                expiry_index = int(listing["expiry_index"])
                strikes: list[tuple[float, int]] = listing["strikes"]
                for strike_index, (strike, strike_mills) in enumerate(strikes):
                    moneyness = math.log(strike / spot)
                    term_iv = 0.18 + 0.025 * math.sqrt(max(1.0, tte_days) / 30.0)
                    skew = 1.0 - 0.16 * moneyness
                    signal_adjustment = (0.04 * pressure) if mode == "signal" else 0.0
                    iv = min(2.0, max(0.05, term_iv * skew + signal_adjustment))
                    for right_index, right in enumerate(("C", "P")):
                        greeks = black_scholes(
                            spot,
                            strike,
                            tte_years,
                            DEFAULT_RATE,
                            DEFAULT_DIVIDEND_YIELD,
                            iv,
                            right,
                        )
                        mid = max(0.0001, float(greeks["price"]))
                        relative_spread = min(
                            0.60,
                            max(0.02, 0.01 + 0.04 * abs(moneyness)),
                        )
                        spread = max(0.02, mid * relative_spread)
                        bid_raw = round(max(0.0, mid - spread / 2.0), 4)
                        ask_raw = round(max(mid + spread / 2.0, bid_raw + 0.01), 4)
                        bid_val: float | None = bid_raw
                        ask_val: float | None = ask_raw
                        row_seed = _mix(
                            seed,
                            asset_index,
                            session_index,
                            bar_index,
                            expiry_index,
                            strike_index,
                            right_index,
                        )
                        mod = row_seed % 100
                        flags: list[str] = []
                        valid_quote = True
                        valid_greeks = True
                        age_seconds = int(row_seed % 30)
                        quote_age_seconds: int | None = age_seconds
                        quote_ts: str | None = _iso_z(event_dt - timedelta(seconds=age_seconds))
                        if mod < 2:
                            flags.append("missing_quote")
                            valid_quote = False
                            valid_greeks = False
                            bid_val = None
                            ask_val = None
                            quote_age_seconds = None
                            quote_ts = None
                        elif mod < 4:
                            flags.append("crossed_quote")
                            valid_quote = False
                            if bid_val is None or bid_val <= 0.01:
                                bid_val = 0.01
                            ask_val = round(bid_val * 0.99, 4)
                        elif mod < 6:
                            flags.append("stale_quote")
                            valid_quote = False
                            age_seconds = 360 + int(row_seed % 240)
                            quote_age_seconds = age_seconds
                            quote_ts = _iso_z(event_dt - timedelta(seconds=age_seconds))
                        elif mod < 8:
                            flags.append("age_unknown")
                            valid_quote = False
                            quote_age_seconds = None
                            quote_ts = None

                        oi_available = session_index > 0
                        open_interest: int | None
                        if oi_available:
                            oi_value = 100 + (
                                _mix(
                                    seed,
                                    asset_index,
                                    session_index - 1,
                                    expiry_index,
                                    strike_index,
                                    right_index,
                                )
                                % 2500
                            )
                            open_interest = int(oi_value // 5 * 5)
                            oi_available_ts: str | None = session_open_iso
                            oi_as_of_session: str | None = previous_session_date
                        else:
                            open_interest = None
                            oi_available_ts = None
                            oi_as_of_session = None
                        contract_id = (
                            f"{asset_id}:{expiry_date.isoformat()}:{right}:{strike_mills}"
                        )
                        bid_size = None if mod < 2 else 1 + (row_seed % 50)
                        ask_size = None if mod < 2 else 1 + ((row_seed >> 8) % 50)
                        yield {
                            "schema_version": SYNTHETIC_SCHEMA_VERSION,
                            "source_id": SYNTHETIC_SOURCE_ID,
                            "source_revision": SYNTHETIC_SOURCE_REVISION,
                            "synthetic": True,
                            "rights_scope_id": SYNTHETIC_RIGHTS_SCOPE,
                            "generator_mode": mode,
                            "asset_id": asset_id,
                            "instrument_id": contract_id,
                            "underlying": asset_id,
                            "right": right,
                            "expiry": expiry_date.isoformat(),
                            "strike_mills": strike_mills,
                            "listing_session_date": listing_session_date.isoformat(),
                            "multiplier": multiplier,
                            "exercise_style": "european",
                            "settlement_type": "cash",
                            "currency": "USD",
                            "exchange": "SYNTH",
                            "event_ts": event_ts,
                            "available_ts": event_ts,
                            "ingest_ts": event_ts,
                            "ingest_batch_id": f"synthetic-{seed}-{mode}-{session_index}",
                            "session_date": session_date.isoformat(),
                            "session_index": session_index,
                            "bar_index": bar_index,
                            "quote_ts": quote_ts,
                            "quote_age_seconds": quote_age_seconds,
                            "spot": _money(spot),
                            "rate": DEFAULT_RATE,
                            "dividend_yield": DEFAULT_DIVIDEND_YIELD,
                            "tte_years": _money(tte_years, 8),
                            "bid": None if bid_val is None else _money(bid_val, 4),
                            "ask": None if ask_val is None else _money(ask_val, 4),
                            "bid_size": bid_size,
                            "ask_size": ask_size,
                            "iv": _money(iv),
                            "delta": _money(float(greeks["delta"])),
                            "gamma": _money(float(greeks["gamma"]), 8),
                            "theta": _money(float(greeks["theta"])),
                            "vega": _money(float(greeks["vega"])),
                            "rho": _money(float(greeks["rho"])),
                            "open_interest": open_interest,
                            "oi_as_of_session": oi_as_of_session,
                            "oi_available_ts": oi_available_ts,
                            "option_volume": int((row_seed >> 16) % 400),
                            "quality_flags": flags,
                            "valid_quote": valid_quote,
                            "valid_greeks": valid_greeks,
                            "mask": {
                                "quote": valid_quote,
                                "greeks": valid_greeks,
                                "oi": oi_available,
                            },
                        }


def _leakage_sentinel_rows(
    bars_by_asset: dict[str, list[dict[str, Any]]],
    mode: SyntheticMode,
    seed: int,
) -> Iterator[dict[str, Any]]:
    for asset_id in SYNTHETIC_ASSETS:
        bars = bars_by_asset[asset_id]
        for index, bar in enumerate(bars[:-1]):
            next_bar = bars[index + 1]
            if int(next_bar["session_index"]) != int(bar["session_index"]):
                continue
            decision_dt: datetime = bar["event_dt"]
            future_dt: datetime = next_bar["event_dt"]
            current_close = float(bar["close"])
            future_close = float(next_bar["close"])
            future_return = (future_close / current_close) - 1.0
            yield {
                "schema_version": SYNTHETIC_SCHEMA_VERSION,
                "source_id": SYNTHETIC_SOURCE_ID,
                "source_revision": SYNTHETIC_SOURCE_REVISION,
                "synthetic": True,
                "rights_scope_id": SYNTHETIC_RIGHTS_SCOPE,
                "generator_mode": mode,
                "leakage_sentinel": True,
                "feature_name": "future_return_1bar",
                "asset_id": asset_id,
                "session_date": bar["row"]["session_date"],
                "session_index": int(bar["session_index"]),
                "bar_index": int(bar["bar_index"]),
                "decision_ts": _iso_z(decision_dt),
                "event_ts": _iso_z(future_dt),
                "future_ts": _iso_z(future_dt),
                "available_ts": _iso_z(future_dt),
                "value": _money(future_return, 10),
                "note": "future-only; must never be available at decision_ts",
            }


def _events_rows(
    schedule: list[dict[str, Any]], mode: SyntheticMode, seed: int
) -> Iterator[dict[str, Any]]:
    if len(schedule) > 20:
        session = schedule[20]
        previous = schedule[19]
        yield {
            "schema_version": SYNTHETIC_SCHEMA_VERSION,
            "source_id": SYNTHETIC_SOURCE_ID,
            "source_revision": SYNTHETIC_SOURCE_REVISION,
            "synthetic": True,
            "rights_scope_id": SYNTHETIC_RIGHTS_SCOPE,
            "generator_mode": mode,
            "event_type": "corporate_action",
            "asset_id": "SYN_B",
            "action": "split",
            "split_factor": 2.0,
            "effective_date": session["session_date"],
            "effective_ts": session["open_ts"],
            "announced_ts": previous["close_ts"],
            "ingest_batch_id": f"synthetic-{seed}-{mode}-events",
        }


def _file_entry(name: str, sha256: str, rows: int, byte_count: int) -> dict[str, Any]:
    return {"sha256": sha256, "rows": rows, "bytes": byte_count}


def _disk_cap_bytes(config: LoadedConfig) -> int:
    raw = config_raw(config)
    limits = raw["limits"]
    assert isinstance(limits, dict)
    return int(float(limits["max_disk_gb_decimal"]) * 1_000_000_000)


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _managed_usage_bytes(config: LoadedConfig, output_dir: Path) -> int:
    """Count managed data/artifact bytes, excluding files this run will replace."""

    roots = (config.data_dir.resolve(), config.artifact_dir.resolve())
    seen: set[Path] = set()
    total = 0
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                total += path.stat().st_size
            except OSError as exc:
                raise BudgetError(f"cannot inspect managed disk usage: {path}") from exc
    if output_dir.exists():
        for name in OUTPUT_FILE_NAMES:
            existing = output_dir / name
            if existing.is_file():
                total -= existing.stat().st_size
    return max(0, total)


def _stage_jsonl(
    path: Path,
    rows: Iterator[dict[str, Any]],
    *,
    max_bytes: int,
    available_free_bytes: int,
) -> tuple[Path, str, int, int]:
    if max_bytes < 0 or available_free_bytes < 0:
        raise BudgetError("synthetic output exceeds configured disk quota")
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
    except OSError as exc:
        raise BudgetError(f"cannot stage synthetic output {path}: {exc}") from exc
    tmp_path = Path(tmp_name)
    digest = hashlib.sha256()
    size = 0
    count = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            for row in rows:
                line = canonical_json_bytes(dict(row)) + b"\n"
                if size + len(line) > max_bytes:
                    raise BudgetError(
                        f"synthetic output would exceed disk quota (max {max_bytes} bytes)"
                    )
                if size + len(line) > available_free_bytes:
                    raise BudgetError("insufficient free disk space for synthetic output")
                handle.write(line)
                digest.update(line)
                size += len(line)
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path, digest.hexdigest(), count, size


def _stage_bytes(
    path: Path,
    data: bytes,
    *,
    max_bytes: int,
    available_free_bytes: int,
) -> tuple[Path, str]:
    if len(data) > max_bytes:
        raise BudgetError(
            f"synthetic output would exceed disk quota (max {max_bytes} bytes)"
        )
    if len(data) > available_free_bytes:
        raise BudgetError("insufficient free disk space for synthetic output")
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
    except OSError as exc:
        raise BudgetError(f"cannot stage synthetic manifest {path}: {exc}") from exc
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path, sha256_bytes(data)


def generate_synthetic_fixture(
    config: LoadedConfig,
    *,
    sessions: int = 3,
    seed: int = 42,
    mode: SyntheticMode = "signal",
) -> SyntheticGenerationResult:
    """Generate the deterministic 3-asset synthetic fixture and manifest."""

    if not isinstance(sessions, int) or isinstance(sessions, bool):
        raise ValidationError("sessions must be an integer")
    if sessions < 1 or sessions > MAX_SESSIONS:
        raise ValidationError(f"sessions must be between 1 and {MAX_SESSIONS}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValidationError("seed must be a non-negative integer")
    if mode not in {"signal", "null"}:
        raise ValidationError("mode must be 'signal' or 'null'")

    output_dir = config.data_dir / "synthetic"
    cap_bytes = _disk_cap_bytes(config)
    baseline_bytes = _managed_usage_bytes(config, output_dir)
    if baseline_bytes >= cap_bytes:
        raise BudgetError(
            f"configured disk quota {cap_bytes} bytes already reached by managed data "
            f"({baseline_bytes} bytes)"
        )
    free_bytes = int(shutil.disk_usage(_existing_ancestor(output_dir)).free)
    if free_bytes <= 0:
        raise BudgetError("insufficient free disk space for synthetic output")

    schedule = _session_schedule(sessions)
    rng = np.random.default_rng(seed)
    bars_by_asset: dict[str, list[dict[str, Any]]] = {}
    for asset_index, asset_id in enumerate(SYNTHETIC_ASSETS):
        bars_by_asset[asset_id] = _generate_bars_for_asset(
            asset_id=asset_id,
            asset_index=asset_index,
            schedule=schedule,
            mode=mode,
            seed=seed,
            rng=rng,
        )

    def bar_rows() -> Iterator[dict[str, Any]]:
        for asset_id in SYNTHETIC_ASSETS:
            for bar in bars_by_asset[asset_id]:
                yield cast(dict[str, Any], bar["row"])

    file_specs: dict[str, tuple[Iterator[dict[str, Any]], int | None]] = {
        "underlying_bars.jsonl": (
            bar_rows(),
            sum(int(session["num_bars"]) for session in schedule) * len(SYNTHETIC_ASSETS),
        ),
        "option_quotes.jsonl": (
            _option_rows(
                bars_by_asset=bars_by_asset,
                schedule=schedule,
                config=config,
                mode=mode,
                seed=seed,
            ),
            None,
        ),
        "leakage_sentinel.jsonl": (
            _leakage_sentinel_rows(bars_by_asset, mode, seed),
            None,
        ),
        "events.jsonl": (_events_rows(schedule, mode, seed), None),
    }

    created_output_dir = not output_dir.exists()
    output_dir.mkdir(parents=True, exist_ok=True)
    staged_paths: list[Path] = []
    files_manifest: dict[str, Any] = {}
    file_hashes: dict[str, str] = {}
    row_counts: dict[str, int] = {}
    staged_total = 0
    try:
        for name, (rows_iter, expected_rows) in file_specs.items():
            path = output_dir / name
            remaining_cap = cap_bytes - baseline_bytes - staged_total
            remaining_free = free_bytes - staged_total
            if expected_rows is not None:
                # Materialize only tiny exact-count bar rows for a clear row_count.
                materialized = list(rows_iter)
                if len(materialized) != expected_rows:
                    raise RuntimeError("synthetic bar row count mismatch")
                tmp_path, digest, row_count, byte_count = _stage_jsonl(
                    path,
                    iter(materialized),
                    max_bytes=remaining_cap,
                    available_free_bytes=remaining_free,
                )
            else:
                tmp_path, digest, row_count, byte_count = _stage_jsonl(
                    path,
                    rows_iter,
                    max_bytes=remaining_cap,
                    available_free_bytes=remaining_free,
                )
            staged_paths.append(tmp_path)
            staged_total += byte_count
            file_hashes[name] = digest
            row_counts[name] = row_count
            files_manifest[name] = _file_entry(name, digest, row_count, byte_count)

        content_descriptor: dict[str, Any] = {
            "mode": mode,
            "seed": seed,
            "sessions": sessions,
            "assets": list(SYNTHETIC_ASSETS),
            "config_sha256": config.sha256,
            "files": {
                name: entry["sha256"] for name, entry in sorted(files_manifest.items())
            },
            "row_counts": dict(sorted(row_counts.items())),
        }
        content_sha256 = canonical_json_sha256(content_descriptor)

        session_details = [
            {
                "session_index": int(session["session_index"]),
                "session_date": str(session["session_date"]),
                "open_ts": str(session["open_ts"]),
                "close_ts": str(session["close_ts"]),
                "num_bars": int(session["num_bars"]),
                "is_early_close": bool(session["is_early_close"]),
            }
            for session in schedule
        ]
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": "synthetic_fixture",
            "generator": {
                "name": GENERATOR_NAME,
                "version": GENERATOR_VERSION,
                "rng": "numpy.random.default_rng / PCG64",
                "numpy_version": np.__version__,
                "deterministic": True,
                "wall_clock_included": False,
            },
            "synthetic": True,
            "real_data_used": False,
            "rights_scope_id": SYNTHETIC_RIGHTS_SCOPE,
            "config_sha256": config.sha256,
            "mode": mode,
            "seed": seed,
            "sessions": sessions,
            "start_date": SYNTHETIC_START_DATE,
            "assets": list(SYNTHETIC_ASSETS),
            "calendar": {
                "id": "XNYS",
                "timezone": "America/New_York",
                "sessions": session_details,
            },
            "files": files_manifest,
            "row_counts": row_counts,
            "content_sha256": content_sha256,
            "notes": [
                "All identities, prices, quotes, Greeks and events are fictitious synthetic data.",
                "leakage_sentinel rows need available_ts > decision_ts; never use at decision.",
                "open_interest is the prior-session report available at the session open.",
                "No licensed market records are included.",
            ],
        }
        manifest_path = output_dir / "manifest.json"
        manifest_bytes = (canonical_json_text(manifest) + "\n").encode("utf-8")
        manifest_tmp, manifest_sha256 = _stage_bytes(
            manifest_path,
            manifest_bytes,
            max_bytes=cap_bytes - baseline_bytes - staged_total,
            available_free_bytes=free_bytes - staged_total,
        )
        staged_paths.append(manifest_tmp)
        staged_total += len(manifest_bytes)
        if baseline_bytes + staged_total > cap_bytes:
            raise BudgetError(
                f"synthetic output would exceed disk quota (max {cap_bytes} bytes)"
            )

        # All files are staged within quota; publish data files first, manifest last.
        for name in OUTPUT_FILE_NAMES:
            source = next(
                path for path in staged_paths if path.name.startswith(f".{name}.")
            )
            os.replace(source, output_dir / name)
        staged_paths.clear()
    except Exception:
        for tmp_path in staged_paths:
            tmp_path.unlink(missing_ok=True)
        if created_output_dir and output_dir.exists():
            try:
                output_dir.rmdir()
            except OSError:
                pass
        raise
    return SyntheticGenerationResult(
        output_dir=output_dir,
        manifest_path=output_dir / "manifest.json",
        manifest_sha256=manifest_sha256,
        content_sha256=content_sha256,
        file_hashes=file_hashes,
        row_counts=row_counts,
        sessions=sessions,
        seed=seed,
        mode=mode,
    )
