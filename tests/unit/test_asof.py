from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from mjepa.config import load_config
from mjepa.data.asof import (
    asof_snapshot,
    build_session_manifest_rows,
    evaluate_greeks_row,
    evaluate_quote_row,
    select_latest_asof,
    snapshot_manifest_row,
)
from mjepa.data.calendar import decision_times
from mjepa.data.schemas import with_record_hash
from mjepa.data.store import CanonicalStore
from mjepa.exceptions import ConfigError
from tests.conftest import REPO_ROOT

ASSET = "SYN_A"
SESSION = "2024-01-02"
EXPIRY = "2024-01-05"
INST = "SYN_A:2024-01-05:C:100000"
FRESH = "SYN_A:2024-01-05:C:105000"
STALE = "SYN_A:2024-01-05:P:95000"
UNKNOWN_AGE = "SYN_A:2024-01-05:P:90000"
FUTURE = "SYN_A:2024-01-05:C:110000"


def _common(
    *,
    event_ts: datetime,
    available_ts: datetime | None = None,
    source_revision: str = "synthetic-v1",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "source_id": "synthetic",
        "schema_version": "1.0.0",
        "source_revision": source_revision,
        "event_ts": event_ts,
        "available_ts": available_ts or event_ts,
        "ingest_ts": available_ts or event_ts,
        "ingest_batch_id": "test-batch",
        "quality_flags": 0,
        **extra,
    }


def _bar(
    decision_ts: datetime,
    *,
    session: str = SESSION,
    close: float = 100.0,
    available_ts: datetime | None = None,
) -> dict[str, Any]:
    row = {
        **_common(event_ts=decision_ts, available_ts=available_ts),
        "instrument_id": ASSET,
        "asset_id": ASSET,
        "session_date": session,
        "bar_start_ts": decision_ts - timedelta(minutes=5),
        "open": close,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": 1000,
        "adjusted_flag": False,
        "interval_seconds": 300,
        "known_split_factor": None,
        "known_dividend_reference": None,
    }
    return with_record_hash(row)


def _quote(
    instrument_id: str,
    decision_ts: datetime,
    *,
    bid: float,
    ask: float,
    quote_event_ts: datetime | None,
    available_ts: datetime | None = None,
    source_revision: str = "synthetic-v1",
    session: str = SESSION,
    quality_flags: int = 0,
) -> dict[str, Any]:
    row = {
        **_common(
            event_ts=decision_ts,
            available_ts=available_ts,
            source_revision=source_revision,
            quality_flags=quality_flags,
        ),
        "instrument_id": instrument_id,
        "asset_id": ASSET,
        "session_date": session,
        "sequence": 0,
        "bid": bid,
        "ask": ask,
        "bid_size": 10,
        "ask_size": 12,
        "quote_event_ts": quote_event_ts,
        "quote_condition": 0,
        "sampling_interval": 300,
        "option_volume": 10,
    }
    return with_record_hash(row)


def _greeks(
    instrument_id: str,
    decision_ts: datetime,
    *,
    vega: float = 0.1,
    IV: float = 0.2,
    session: str = SESSION,
) -> dict[str, Any]:
    row = {
        **_common(event_ts=decision_ts),
        "instrument_id": instrument_id,
        "asset_id": ASSET,
        "session_date": session,
        "IV": IV,
        "delta": 0.5,
        "gamma": 0.01,
        "theta": -0.02,
        "vega": vega,
        "rho": 0.05,
        "underlying_spot": 100.0,
        "rate": 0.04,
        "div_yield": 0.01,
        "TTE_years": 0.01,
        "model_id": "test-model",
        "units_id": "per_share_v1",
        "price_source": "mid",
        "invalid_reason": None,
    }
    return with_record_hash(row)


def _oi(
    instrument_id: str,
    available_ts: datetime,
    *,
    report_ts: datetime | None = None,
    quantity: int = 100,
    session: str = SESSION,
) -> dict[str, Any]:
    row = {
        **_common(event_ts=available_ts, available_ts=available_ts),
        "instrument_id": instrument_id,
        "asset_id": ASSET,
        "session_date": session,
        "report_ts": report_ts or available_ts,
        "as_of_session": "2024-01-01",
        "open_interest": quantity,
        "availability_provenance": "test_prior_report",
    }
    return with_record_hash(row)


def _action(
    *,
    available_ts: datetime,
    effective_ts: datetime,
    announced_ts: datetime,
) -> dict[str, Any]:
    row = {
        **_common(event_ts=effective_ts, available_ts=available_ts),
        "instrument_id": ASSET,
        "asset_id": ASSET,
        "announced_ts": announced_ts,
        "effective_ts": effective_ts,
        "split_factor": 2.0,
        "dividend_amount": None,
        "currency": "USD",
    }
    return with_record_hash(row)


def _make_store(
    tmp_path: Path,
    *,
    include_future: bool = True,
) -> tuple[CanonicalStore, list[datetime], dict[str, list[dict[str, Any]]]]:
    times = decision_times(SESSION)
    t0, t1 = times[0], times[1]
    next_times = decision_times("2024-01-03")
    t_future = times[-1]
    store = CanonicalStore(
        tmp_path,
        provider="synthetic",
        synthetic=True,
        rights_scope_id="synthetic-local",
    )
    bars = [
        _bar(t0, close=100.0, available_ts=t0),
        _bar(t1, close=101.0, available_ts=t1),
    ]
    quotes = [
        _quote(INST, t0, bid=1.0, ask=1.1, quote_event_ts=t0, available_ts=t0),
        _quote(
            INST,
            t0,
            bid=1.5,
            ask=1.6,
            quote_event_ts=t0,
            available_ts=t1,
            source_revision="synthetic-v2",
        ),
        _quote(FRESH, t0, bid=0.0, ask=0.5, quote_event_ts=t0, available_ts=t0),
        _quote(STALE, t0, bid=0.4, ask=0.5, quote_event_ts=t0 - timedelta(seconds=400)),
        _quote(
            UNKNOWN_AGE,
            t0,
            bid=0.3,
            ask=0.4,
            quote_event_ts=None,
            available_ts=t0,
            quality_flags=8,
        ),
        _quote(
            INST,
            next_times[0],
            bid=99.0,
            ask=100.0,
            quote_event_ts=next_times[0],
            available_ts=next_times[0],
            session="2024-01-03",
        ),
    ]
    if include_future:
        quotes.append(
            _quote(FUTURE, t_future, bid=0.01, ask=0.02, quote_event_ts=t_future)
        )
        bars.append(
            _bar(t_future, session=SESSION, close=999.0, available_ts=t_future)
        )
    greeks = [
        _greeks(INST, t0, vega=0.1),
        _greeks(FRESH, t0, vega=-1.0),
    ]
    oi_rows = [
        _oi(INST, t0, quantity=100),
        _oi(INST, t1, quantity=200),
        _oi(STALE, t1, quantity=50),
    ]
    actions = [
        _action(
            available_ts=t0,
            effective_ts=t0 + timedelta(days=5),
            announced_ts=t0 - timedelta(days=1),
        ),
    ]
    store.write_table("underlying_bars", bars)
    store.write_table("option_quotes", quotes)
    store.write_table("option_greeks", greeks)
    store.write_table("open_interest", oi_rows)
    store.write_table("corporate_actions", actions)
    return store, times, {"bars": bars, "quotes": quotes}


def test_exact_asof_selection_revisions_freshness_and_masks(tmp_path: Path) -> None:
    golden = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "golden_asof_selection.json").read_text(
            encoding="utf-8"
        )
    )
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    store, times, _ = _make_store(tmp_path)
    t0, t1 = times[0], times[1]
    snapshot0 = asof_snapshot(store, config, ASSET, t0)

    assert snapshot0["underlying_bar"]["event_ts"] == t0
    assert snapshot0["underlying_bar"]["close"] == pytest.approx(golden["bar_close"])
    assert snapshot0["validity"] is True
    assert snapshot0["asset_id"] == ASSET
    assert snapshot0["session_date"] == SESSION

    inst = snapshot0["quotes"][INST]
    assert inst["bid"] == pytest.approx(golden["selected_bid"])
    assert inst["ask"] == pytest.approx(golden["selected_ask"])
    assert inst["source_revision"] == golden["selected_source_revision"]
    assert inst["valid_quote"] is True
    assert inst["tradable"] is True
    assert inst["quote_age_seconds"] == pytest.approx(0.0)

    fresh = snapshot0["quotes"][FRESH]
    assert fresh["valid_quote"] is True
    assert fresh["zero_bid"] if "zero_bid" in fresh else fresh["bid"] == 0.0
    assert fresh["tradable"] is False

    stale = snapshot0["quotes"][STALE]
    assert stale["stale"] is True
    assert stale["valid_quote"] is False
    assert stale["quote_age_seconds"] == pytest.approx(
        golden["stale_quote_age_seconds"]
    )

    unknown = snapshot0["quotes"][UNKNOWN_AGE]
    assert unknown["age_unknown"] is True
    assert unknown["valid_quote"] is False
    assert unknown["quote_age_seconds"] is None

    assert FUTURE not in snapshot0["quotes"]
    assert len(snapshot0["quotes"]) == golden["quote_count"]
    assert snapshot0["stale_count"] == golden["stale_count"]
    assert snapshot0["coverage"] == pytest.approx(golden["coverage"])

    assert snapshot0["greeks"][INST]["valid_greeks"] is True
    assert snapshot0["greeks"][FRESH]["valid_greeks"] is False
    assert snapshot0["greeks"][FRESH]["invalid_reason"] == "invalid_greek_values"

    assert snapshot0["open_interest"][INST]["open_interest"] == golden["open_interest"]
    assert STALE not in snapshot0["open_interest"]

    assert len(snapshot0["events"]) == 1
    assert snapshot0["events"][0]["available_ts"] == t0
    assert snapshot0["latest_available_ts"] == t0
    assert len(snapshot0["snapshot_hash"]) == 64

    manifest = snapshot_manifest_row(snapshot0)
    assert manifest["asset_id"] == ASSET
    assert manifest["decision_ts"] == t0
    assert manifest["coverage"] == pytest.approx(0.5)
    assert manifest["stale_count"] == 2
    assert manifest["validity"] is True
    assert manifest["session_id"] == SESSION
    assert manifest["source_partition_hashes"].startswith("{")
    fast_rows = build_session_manifest_rows(store, config, ASSET, SESSION)
    fast_at_t0 = next(row for row in fast_rows if row["decision_ts"] == t0)
    assert fast_at_t0["snapshot_hash"] == manifest["snapshot_hash"]
    assert fast_at_t0["coverage"] == pytest.approx(manifest["coverage"])
    assert fast_at_t0["stale_count"] == manifest["stale_count"]

    # At t1, the newer revision is now available and must be chosen by
    # availability time, not retroactively before it is published.
    snapshot1 = asof_snapshot(store, config, ASSET, t1)
    assert snapshot1["underlying_bar"]["event_ts"] == t1
    assert snapshot1["underlying_bar"]["close"] == pytest.approx(101.0)
    assert snapshot1["quotes"][INST]["source_revision"] == "synthetic-v2"
    assert snapshot1["quotes"][INST]["bid"] == pytest.approx(1.5)
    assert snapshot1["quotes"][STALE]["valid_quote"] is False
    assert snapshot1["quotes"][FRESH]["valid_quote"] is True
    assert snapshot1["quotes"][FRESH]["quote_age_seconds"] == pytest.approx(300.0)
    assert snapshot1["open_interest"][INST]["open_interest"] == 200
    assert snapshot1["open_interest"][STALE]["open_interest"] == 50


def test_snapshot_hash_ignores_future_rows_and_requires_grid_instant(tmp_path: Path) -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    store_a, times, _ = _make_store(tmp_path / "a", include_future=False)
    store_b, _, _ = _make_store(tmp_path / "b", include_future=True)
    t0 = times[0]
    snapshot_a = asof_snapshot(store_a, config, ASSET, t0)
    snapshot_b = asof_snapshot(store_b, config, ASSET, t0)
    assert snapshot_a["snapshot_hash"] == snapshot_b["snapshot_hash"]
    assert snapshot_a["source_partition_hashes"] != snapshot_b["source_partition_hashes"]
    assert snapshot_a["quotes"].keys() == snapshot_b["quotes"].keys()
    with pytest.raises(ConfigError, match="not on the decision grid"):
        asof_snapshot(store_a, config, ASSET, t0 + timedelta(seconds=30))


def test_no_backward_fill_across_session_and_helpers() -> None:
    times_day1 = decision_times("2024-01-02")
    times_day2 = decision_times("2024-01-03")
    older = _quote(
        INST,
        times_day1[-1],
        bid=1.0,
        ask=1.1,
        quote_event_ts=times_day1[-1],
        session="2024-01-02",
    )
    newer = _quote(
        INST,
        times_day2[0],
        bid=2.0,
        ask=2.1,
        quote_event_ts=times_day2[0],
        session="2024-01-02",  # deliberately wrong session to test filter boundary
    )
    selected = select_latest_asof(
        [older, newer],
        times_day2[0],
        session_date="2024-01-02",
    )
    assert selected is not None
    assert selected["bid"] == pytest.approx(2.0)
    selected_day1 = select_latest_asof(
        [older, newer],
        times_day2[0],
        session_date="2024-01-03",
    )
    assert selected_day1 is None
    only_old = _quote(
        INST,
        times_day1[-1],
        bid=1.0,
        ask=1.1,
        quote_event_ts=times_day1[-1],
        session="2024-01-02",
    )
    assert (
        select_latest_asof(
            [only_old], times_day2[0], session_date="2024-01-03"
        )
        is None
    )

    # Stale/invalid checks are conservative even if called directly.
    quote = _quote(
        INST,
        times_day1[0],
        bid=1.0,
        ask=1.1,
        quote_event_ts=times_day1[0],
    )
    valid = evaluate_quote_row(
        quote, times_day1[0], max_quote_age_seconds=300
    )
    assert valid["valid_quote"] is True
    crossed = dict(quote)
    crossed["ask"] = 0.5
    assert evaluate_quote_row(
        crossed, times_day1[0], max_quote_age_seconds=300
    )["valid_quote"] is False
    assert evaluate_greeks_row(_greeks(INST, times_day1[0]))["valid_greeks"] is True
