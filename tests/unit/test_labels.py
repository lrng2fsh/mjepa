from __future__ import annotations

import math
from datetime import timedelta

import pytest

from mjepa.data.calendar import decision_times
from mjepa.features.labels import (
    TARGET_VERSION,
    apply_regime_labels,
    compute_labels_for_session,
    fit_regime_thresholds,
)

SESSION = "2024-01-02"


def _bars(closes: list[float], *, available_offset_seconds: int = 0) -> list[dict]:
    times = decision_times(SESSION)
    rows = []
    for index, close in enumerate(closes):
        ts = times[index]
        rows.append(
            {
                "asset_id": "SYN_A",
                "session_date": SESSION,
                "event_ts": ts,
                "available_ts": ts + timedelta(seconds=available_offset_seconds),
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 100,
            }
        )
    return rows


def test_hand_label_returns_realized_variance_and_availability() -> None:
    closes = [100.0, 100.0 * math.exp(0.01), 100.0 * math.exp(0.01 - 0.02)]
    bars = _bars(closes, available_offset_seconds=5)
    rows = compute_labels_for_session(
        asset_id="SYN_A",
        session_date=SESSION,
        fold="D1",
        role="train",
        bars_rows=bars,
        decision_ts_list=decision_times(SESSION)[:3],
        horizons=[1, 2],
        rv_floor=1e-12,
    )
    by_key = {(row["decision_ts"], row["horizon_steps"]): row for row in rows}
    t0 = bars[0]["event_ts"]
    h1 = by_key[(t0, 1)]
    assert h1["target_version"] == TARGET_VERSION
    assert h1["valid"] is True
    assert h1["R_H"] == pytest.approx(0.01)
    assert h1["RV_H"] == pytest.approx(0.0001)
    assert h1["Y_H"] == pytest.approx(math.log(0.0001))
    assert h1["label_end_ts"] == bars[1]["event_ts"]
    assert h1["label_available_ts"] == bars[1]["available_ts"]
    h2 = by_key[(t0, 2)]
    assert h2["R_H"] == pytest.approx(-0.01)
    assert h2["RV_H"] == pytest.approx(0.0005)
    assert h2["Y_H"] == pytest.approx(math.log(0.0005))
    assert h2["label_end_ts"] == bars[2]["event_ts"]
    assert h2["label_available_ts"] == bars[2]["available_ts"]


def test_zero_rv_floor_missing_future_and_no_overnight_masks() -> None:
    flat_bars = _bars([100.0, 100.0, 100.0])
    rows = compute_labels_for_session(
        asset_id="SYN_A",
        session_date=SESSION,
        fold="D1",
        role="train",
        bars_rows=flat_bars,
        decision_ts_list=decision_times(SESSION)[:3],
        horizons=[2],
        rv_floor=1e-12,
    )
    first = rows[0]
    assert first["valid"] is True
    assert first["RV_H"] == pytest.approx(0.0)
    assert first["Y_H"] == pytest.approx(math.log(1e-12))

    beyond = compute_labels_for_session(
        asset_id="SYN_A",
        session_date=SESSION,
        fold="D1",
        role="train",
        bars_rows=flat_bars,
        decision_ts_list=decision_times(SESSION)[:3],
        horizons=[6],
        rv_floor=1e-12,
    )
    assert all(not row["valid"] or row["horizon_steps"] == 6 for row in beyond)
    # The last decision cannot see 6 future bars within the session.
    last_row = beyond[-1]
    assert last_row["valid"] is False
    assert last_row["invalid_reason"] == "label_beyond_session"
    assert last_row["Y_H"] is None

    missing = compute_labels_for_session(
        asset_id="SYN_A",
        session_date=SESSION,
        fold="D1",
        role="train",
        bars_rows=[flat_bars[0], flat_bars[2]],
        decision_ts_list=decision_times(SESSION)[:3],
        horizons=[1],
        rv_floor=1e-12,
    )
    assert missing[0]["valid"] is False
    assert missing[0]["invalid_reason"] == "missing_future_bar"

    # A next-session bar with earlier/later timestamps cannot satisfy same-session labels.
    times = decision_times("2024-01-03")
    next_session_bar = {
        "asset_id": "SYN_A",
        "session_date": "2024-01-03",
        "event_ts": times[0],
        "available_ts": times[0],
        "open": 100.0,
        "high": 100.0,
        "low": 100.0,
        "close": 110.0,
        "volume": 100,
    }
    last = compute_labels_for_session(
        asset_id="SYN_A",
        session_date=SESSION,
        fold="D1",
        role="train",
        bars_rows=[flat_bars[-1], next_session_bar],
        decision_ts_list=[flat_bars[-1]["event_ts"], times[0]],
        horizons=[1],
        rv_floor=1e-12,
    )
    assert all(not row["valid"] for row in last)


def test_regime_thresholds_train_only_and_labels() -> None:
    rows = [
        {
            "asset_id": "SYN_A",
            "horizon_steps": 6,
            "valid": True,
            "Y_H": float(index),
            "role": "train",
        }
        for index in range(10)
    ]
    thresholds = fit_regime_thresholds(rows, horizon_steps=6, asset_id=None)
    assert thresholds["low_log_rv"] == pytest.approx(1.8)
    assert thresholds["high_log_rv"] == pytest.approx(7.2)
    labels = apply_regime_labels([0.0, 9.0, 5.0], thresholds)
    assert labels == ["compression", "expansion", "middle"]
    # Equality at threshold maps to middle (strict inequalities for tails).
    equal_labels = apply_regime_labels(
        [thresholds["low_log_rv"], thresholds["high_log_rv"]], thresholds
    )
    assert equal_labels == ["middle", "middle"]
    insufficient = fit_regime_thresholds(
        rows, horizon_steps=6, asset_id="SYN_A", min_asset_observations=200
    )
    assert math.isnan(insufficient["low_log_rv"])
    assert apply_regime_labels([1.0], insufficient) == ["unavailable"]
