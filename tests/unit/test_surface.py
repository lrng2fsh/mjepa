from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from mjepa.config import load_config
from mjepa.data.calendar import decision_times
from mjepa.features.context import CONTEXT_CHANNELS, compute_context
from mjepa.features.surface import (
    SURFACE_CHANNELS,
    build_surface,
    moneyness_bin,
    surface_meets_primary_coverage,
    tte_bin,
)
from tests.conftest import REPO_ROOT

ASSET = "SYN_A"
SESSION = "2024-01-02"


def _instrument(
    instrument_id: str,
    *,
    right: str = "C",
    strike_mills: int = 100000,
    expiry_ts: datetime | None = None,
    asset_id: str = ASSET,
    standard_only: bool = True,
    exercise_style: str = "european",
) -> dict:
    return {
        "instrument_id": instrument_id,
        "asset_id": asset_id,
        "right": right,
        "strike_mills": strike_mills,
        "expiry_ts": expiry_ts or datetime(2024, 1, 5, 21, 0, tzinfo=UTC),
        "effective_from": datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
        "effective_to": None,
        "standard_only": standard_only,
        "exercise_style": exercise_style,
    }


def _quote(
    instrument_id: str,
    *,
    bid: float = 1.0,
    ask: float = 1.1,
    bid_size: int = 10,
    ask_size: int = 12,
    age: float | None = 5.0,
    option_volume: int | None = 7,
    valid_quote: bool = True,
) -> dict:
    return {
        "instrument_id": instrument_id,
        "asset_id": ASSET,
        "bid": bid,
        "ask": ask,
        "bid_size": bid_size,
        "ask_size": ask_size,
        "quote_age_seconds": age,
        "option_volume": option_volume,
        "valid_quote": valid_quote,
        "quote_event_ts": datetime(2024, 1, 2, 14, 34, 55, tzinfo=UTC)
        if age is not None
        else None,
    }


def _greek(
    instrument_id: str,
    *,
    iv: float = 0.2,
    delta: float = 0.5,
    theta: float = -0.02,
    vega: float = 10.0,
    rho: float = 5.0,
    gamma: float = 0.01,
    spot: float = 100.0,
    valid_greeks: bool = True,
) -> dict:
    return {
        "instrument_id": instrument_id,
        "asset_id": ASSET,
        "IV": iv,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
        "rho": rho,
        "underlying_spot": spot,
        "valid_greeks": valid_greeks,
    }


def _snapshot(decision_ts: datetime, quotes: dict, greeks: dict, oi: dict) -> dict:
    return {
        "asset_id": ASSET,
        "session_date": SESSION,
        "decision_ts": decision_ts,
        "feature_version": "surface-v1",
        "underlying_bar": {"close": 100.0, "event_ts": decision_ts, "available_ts": decision_ts},
        "quotes": quotes,
        "greeks": greeks,
        "open_interest": oi,
        "events": [],
        "validity": True,
    }


def test_bin_edges_are_left_closed_right_open_with_closed_final_edge() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    surface = config.raw["surface"]
    edges_m = surface["moneyness_edges"]
    edges_e = surface["tte_days_edges"]
    assert moneyness_bin(edges_m[0], edges_m) == 0
    assert moneyness_bin(edges_m[1], edges_m) == 1
    assert moneyness_bin(math.nextafter(edges_m[1], edges_m[0]), edges_m) == 0
    assert moneyness_bin(edges_m[-1], edges_m) == len(edges_m) - 2
    assert moneyness_bin(edges_m[0] - 1e-9, edges_m) is None
    assert moneyness_bin(edges_m[-1] + 1e-9, edges_m) is None
    assert tte_bin(edges_e[0], edges_e) == 0
    assert tte_bin(edges_e[1], edges_e) == 1
    assert tte_bin(math.nextafter(edges_e[1], edges_e[0]), edges_e) == 0
    assert tte_bin(edges_e[-1], edges_e) == len(edges_e) - 2
    assert tte_bin(edges_e[-1] + 1e-9, edges_e) is None
    assert tte_bin(-1.0, edges_e) is None


def test_surface_channels_median_masks_and_previous_grid_changes() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    decision_times_ = decision_times(SESSION)
    t0 = decision_times_[0]
    t1 = decision_times_[1]
    expiry = datetime(2024, 1, 5, 21, 0, tzinfo=UTC)
    instruments = {
        "INST_A": _instrument("INST_A", strike_mills=100000, expiry_ts=expiry),
        "INST_B": _instrument("INST_B", strike_mills=100200, expiry_ts=expiry),
        "ZERO_DTE": _instrument(
            "ZERO_DTE",
            strike_mills=100000,
            expiry_ts=datetime(2024, 1, 2, 21, 0, tzinfo=UTC),
        ),
        "OUT_OF_RANGE": _instrument("OUT_OF_RANGE", strike_mills=200000, expiry_ts=expiry),
        "NON_STANDARD": _instrument(
            "NON_STANDARD", strike_mills=100000, expiry_ts=expiry, standard_only=False
        ),
        "AMERICAN": _instrument(
            "AMERICAN", strike_mills=100000, expiry_ts=expiry, exercise_style="american"
        ),
        "NO_GREEKS": _instrument("NO_GREEKS", strike_mills=110000, expiry_ts=expiry),
    }
    quotes = {
        "INST_A": _quote(
            "INST_A",
            bid=1.0,
            ask=1.1,
            bid_size=10,
            ask_size=12,
            age=5.0,
            option_volume=7,
        ),
        "INST_B": _quote(
            "INST_B",
            bid=1.2,
            ask=1.3,
            bid_size=20,
            ask_size=22,
            age=15.0,
            option_volume=9,
        ),
        "ZERO_DTE": _quote("ZERO_DTE"),
        "OUT_OF_RANGE": _quote("OUT_OF_RANGE"),
        "NON_STANDARD": _quote("NON_STANDARD"),
        "AMERICAN": _quote("AMERICAN"),
        "NO_GREEKS": _quote("NO_GREEKS", bid=2.0, ask=2.2),
    }
    greeks = {
        "INST_A": _greek("INST_A", iv=0.20, delta=0.5, theta=-0.02, vega=10.0, rho=5.0, gamma=0.01),
        "INST_B": _greek("INST_B", iv=0.24, delta=0.6, theta=-0.04, vega=12.0, rho=6.0, gamma=0.02),
        "ZERO_DTE": _greek("ZERO_DTE"),
        "OUT_OF_RANGE": _greek("OUT_OF_RANGE"),
        "NON_STANDARD": _greek("NON_STANDARD"),
        "AMERICAN": _greek("AMERICAN"),
    }
    oi = {
        "INST_A": {"instrument_id": "INST_A", "open_interest": 100, "oi_available": True},
        "INST_B": {"instrument_id": "INST_B", "open_interest": 200, "oi_available": False},
    }
    snapshot0 = _snapshot(t0, quotes, greeks, oi)
    result0, state0 = build_surface(snapshot0, instruments, config, previous_state={})
    assert result0.values.shape == (2, 16, 8, 16)
    assert result0.mask.shape == (2, 16, 8, 16)
    assert SURFACE_CHANNELS[0] == "mid_rel"
    assert result0.invalid_reasons["zero_dte_excluded"] >= 1
    assert result0.invalid_reasons["out_of_range_contract"] >= 1
    assert result0.invalid_reasons["non_standard_instrument"] >= 1
    assert result0.invalid_reasons["unsupported_exercise_style"] >= 1

    tte_days = (expiry - t0).total_seconds() / 86400.0
    m_idx = moneyness_bin(0.0, config.raw["surface"]["moneyness_edges"])
    e_idx = tte_bin(tte_days, config.raw["surface"]["tte_days_edges"])
    assert m_idx is not None and e_idx is not None
    cell_values = result0.values[0, m_idx, e_idx]
    cell_mask = result0.mask[0, m_idx, e_idx]
    assert cell_mask[0] and cell_mask[2] and cell_mask[13]
    mid_a = (1.0 + 1.1) / 2 / 100.0
    mid_b = (1.2 + 1.3) / 2 / 100.0
    assert cell_values[0] == pytest.approx((mid_a + mid_b) / 2, rel=1e-6)
    assert cell_values[2] == pytest.approx((0.2 + 0.24) / 2, rel=1e-6)
    assert cell_values[13] == pytest.approx(math.log1p(2))
    assert cell_values[8] == pytest.approx(math.log1p(100))
    assert cell_values[9] == pytest.approx((math.log1p(7) + math.log1p(9)) / 2)
    assert cell_values[10] == pytest.approx((math.log1p(10) + math.log1p(20)) / 2)
    assert cell_values[12] == pytest.approx((math.log1p(5) + math.log1p(15)) / 2)
    assert not cell_mask[14]
    assert not cell_mask[15]
    assert np.all(np.isfinite(result0.values))
    assert result0.coverage == pytest.approx(1 / (2 * 16 * 8))
    assert surface_meets_primary_coverage(result0, 0.25) is False
    assert math.log1p(0) == 0  # known empty cells represented by channel 13
    # A stale/missing quote keeps cell mask false for quote cells rather than inventing values.
    snapshot_missing = _snapshot(
        t0,
        {"INST_A": _quote("INST_A", valid_quote=False)},
        {"INST_A": _greek("INST_A")},
        {},
    )
    missing_result, _ = build_surface(
        snapshot_missing,
        {"INST_A": instruments["INST_A"]},
        config,
        previous_state={},
    )
    assert missing_result.mask[0, m_idx, e_idx, 0] is np.False_
    assert missing_result.mask[0, m_idx, e_idx, 2] is np.True_

    # Next grid: same contracts update IV/mid and produce same-contract changes.
    quotes1 = {
        "INST_A": _quote("INST_A", bid=1.5, ask=1.6, age=5.0),
        "INST_B": _quote("INST_B", bid=1.2, ask=1.3, age=15.0),
    }
    greeks1 = {
        "INST_A": _greek("INST_A", iv=0.26),
        "INST_B": _greek("INST_B", iv=0.24),
    }
    snapshot1 = _snapshot(t1, quotes1, greeks1, {})
    result1, state1 = build_surface(
        snapshot1, instruments, config, previous_state=state0
    )
    middle_a = (1.5 + 1.6) / 2 / 100.0
    assert result1.mask[0, m_idx, e_idx, 14]
    assert result1.mask[0, m_idx, e_idx, 15]
    # Same-cell median of per-contract changes: A changed, B unchanged -> median change.
    prev_mid_a = (1.0 + 1.1) / 2 / 100.0
    change_a = math.log(middle_a / prev_mid_a)
    assert result1.values[0, m_idx, e_idx, 14] == pytest.approx((0.06 + 0.0) / 2)
    assert result1.values[0, m_idx, e_idx, 15] == pytest.approx((change_a + 0.0) / 2)

    snapshot2 = _snapshot(t1, {"INST_A": quotes1["INST_A"]}, {"INST_A": greeks1["INST_A"]}, {})
    result2, _ = build_surface(
        snapshot2, instruments, config, previous_state=state1
    )
    # INST_B absent on previous grid => same-contract change masks are false for it.
    assert result2.mask[0, m_idx, e_idx, 14]
    assert result2.mask[0, m_idx, e_idx, 15]
    only_a_result, _ = build_surface(
        _snapshot(t1, {}, {}, {}), instruments, config, previous_state=state0
    )
    assert not only_a_result.mask[0, m_idx, e_idx, 0]

    missing_spot = _snapshot(t0, quotes, {}, {})
    missing_spot["underlying_bar"] = None
    empty, _ = build_surface(missing_spot, instruments, config, previous_state={})
    assert empty.coverage == 0.0
    assert not np.any(empty.mask)
    assert "missing_underlying_spot" in empty.invalid_reasons
    assert state1


def test_context_channels_causal_hand_calculation_and_future_invariance() -> None:
    times = decision_times("2024-01-02")
    bars = []
    closes = [100.0]
    for index in range(16):
        if index > 0:
            closes.append(closes[-1] * math.exp(0.001 * (1 if index % 2 == 0 else -1)))
        price = closes[-1]
        bars.append(
            {
                "asset_id": ASSET,
                "session_date": SESSION,
                "event_ts": times[index],
                "available_ts": times[index],
                "open": price - 0.1,
                "high": price + 0.5,
                "low": price - 0.5,
                "close": price,
                "volume": 1000 + index,
            }
        )
    target = times[14]
    context = compute_context(
        bars, target, session_date=SESSION, interval_minutes=5, known_earnings_days=None
    )
    assert context.values.shape == (12,)
    assert context.mask.shape == (12,)
    assert context.mask[:11].all()
    assert not context.mask[11]
    assert context.values[0] == pytest.approx(
        math.log(closes[14] / closes[13])
    )
    assert context.values[1] == pytest.approx(
        math.log(closes[14] / closes[11])
    )
    assert context.values[2] == pytest.approx(
        math.log(closes[14] / closes[8])
    )
    returns = [
        math.log(closes[14 - lag + 1] / closes[14 - lag])
        for lag in range(12)
    ]
    assert context.values[3] == pytest.approx(sum(r * r for r in returns))
    assert context.values[4] == pytest.approx(math.log1p(1014))
    assert context.values[5] == pytest.approx(
        float(np.mean([math.log1p(1000 + index) for index in range(3, 15)]))
    )
    open14 = bars[14]["open"]
    high14 = bars[14]["high"]
    low14 = bars[14]["low"]
    close14 = bars[14]["close"]
    assert context.values[6] == pytest.approx((high14 - low14) / close14)
    assert context.values[7] == pytest.approx((close14 - open14) / open14)
    assert context.values[9] == pytest.approx(
        math.sin(2 * math.pi * context.session_fraction)
    )
    assert context.values[10] == pytest.approx(
        math.cos(2 * math.pi * context.session_fraction)
    )

    future_bars = bars + [
        {
            "asset_id": ASSET,
            "session_date": SESSION,
            "event_ts": times[15],
            "available_ts": times[15],
            "open": 999.0,
            "high": 1000.0,
            "low": 998.0,
            "close": 999.5,
            "volume": 999999,
        }
    ]
    after_future = compute_context(
        future_bars, target, session_date=SESSION, interval_minutes=5
    )
    assert np.array_equal(context.values, after_future.values)
    assert np.array_equal(context.mask, after_future.mask)

    early = compute_context(bars, times[0], session_date=SESSION, interval_minutes=5)
    assert not early.mask[0]
    assert not early.mask[1]
    assert not early.mask[2]
    assert not early.mask[3]
    assert early.mask[4]
    assert not early.mask[5]
    assert early.mask[6]
    # Missing bar at t-1 masks r1 rather than backward-filling.
    gap_bars = [bar for bar in bars if bar["event_ts"] != times[13]]
    gap = compute_context(gap_bars, target, session_date=SESSION, interval_minutes=5)
    assert not gap.mask[0]
    assert len(CONTEXT_CHANNELS) == 12
    assert gap.values[0] == 0.0
