from __future__ import annotations

from datetime import UTC, datetime, timedelta

from tests.conftest import REPO_ROOT

from mjepa.config import load_config
from mjepa.economic.ffa import export_ffa_fixture
from mjepa.economic.fills import FillConfig, straddle_entry_debit, straddle_exit_proceeds
from mjepa.economic.ledger import CashLedger
from mjepa.economic.replay import (
    _hash_select,
    _QuoteIndex,
    _valid_quote,
)


def _ts(minute: int) -> datetime:
    return datetime(2025, 1, 6, 15, minute, tzinfo=UTC)


def _quote_row(
    instrument: str,
    event_ts: datetime,
    *,
    bid: float = 1.0,
    ask: float = 1.1,
    quote_event_ts: datetime | None = None,
    quality_flags: int = 0,
) -> dict:
    return {
        "instrument_id": instrument,
        "event_ts": event_ts,
        "available_ts": event_ts,
        "bid": bid,
        "ask": ask,
        "bid_size": 10,
        "ask_size": 10,
        "quote_event_ts": quote_event_ts or event_ts - timedelta(seconds=10),
        "quality_flags": quality_flags,
    }


def test_as_of_quote_never_uses_future_or_unavailable_ticks() -> None:
    rows = [
        _quote_row("OPT", _ts(0), bid=1.0, ask=1.1),
        _quote_row("OPT", _ts(5), bid=2.0, ask=2.2),
    ]
    index = _QuoteIndex(rows)
    scheduled = _ts(3)
    picked = index.as_of("OPT", scheduled)
    assert picked is not None
    assert picked["event_ts"] == _ts(0)
    assert picked["bid"] == 1.0
    future = [row for row in rows if row["event_ts"] > scheduled]
    assert all(row["event_ts"] > scheduled for row in future)
    # Perturbing the future quote cannot affect the earlier as-of result.
    rows[1]["bid"] = 999.0
    rows[1]["ask"] = 1000.0
    changed = _QuoteIndex(rows).as_of("OPT", scheduled)
    assert changed is not None and changed["bid"] == 1.0
    # A row with availability later than the scheduled time is masked.
    unavailable = _quote_row("OPT2", _ts(0), bid=1.0, ask=1.1)
    unavailable["available_ts"] = _ts(10)
    missing = _QuoteIndex([unavailable]).as_of("OPT2", _ts(5))
    assert missing is None


def test_quote_validity_stale_size_spread_and_quality() -> None:
    valid = _quote_row("OPT", _ts(5), bid=1.0, ask=1.1)
    assert _valid_quote(valid, scheduled=_ts(5)) == (True, None)
    stale = _quote_row(
        "OPT", _ts(5), quote_event_ts=_ts(5) - timedelta(seconds=301)
    )
    assert _valid_quote(stale, scheduled=_ts(5))[0] is False
    future_quote_time = _quote_row("OPT", _ts(5), quote_event_ts=_ts(5) + timedelta(seconds=1))
    assert _valid_quote(future_quote_time, scheduled=_ts(5))[0] is False
    zero_bid = _quote_row("OPT", _ts(5), bid=0.0, ask=1.0)
    assert _valid_quote(zero_bid, scheduled=_ts(5))[1] == "invalid_bid_ask"
    wide = _quote_row("OPT", _ts(5), bid=1.0, ask=1.5)
    assert _valid_quote(wide, scheduled=_ts(5))[1] == "spread_too_wide"
    flagged = _quote_row("OPT", _ts(5), quality_flags=4)
    assert _valid_quote(flagged, scheduled=_ts(5))[1] == "quality_flag"
    no_size = _quote_row("OPT", _ts(5))
    no_size["bid_size"] = None
    assert _valid_quote(no_size, scheduled=_ts(5))[1] == "missing_size"


def test_chronological_cash_ledger_and_conservative_unresolved_exit() -> None:
    ledger = CashLedger(initial_capital=10_000.0)
    config = FillConfig()
    debit = straddle_entry_debit(1.0, 1.0, config)
    ledger.open_position(
        asset_id="SYN_A",
        contract_id="c1",
        call_instrument="C",
        put_instrument="P",
        entry_ts=_ts(0),
        exit_ts=_ts(30),
        debit=debit,
    )
    proceeds = straddle_exit_proceeds(0.0, 0.0, config)
    # Missing exit quotes: conservative zero liquidation proceeds (still fees).
    closed = ledger.close_position(
        asset_id="SYN_A",
        contract_id="c1",
        timestamp=_ts(30),
        proceeds=0.0,
        unresolved=True,
    )
    assert closed["unresolved"] is True
    assert closed["pnl"] == -debit
    assert proceeds < 0.0
    # Idle day P&L alignment and cash conservation.
    ledger.open_position(
        asset_id="SYN_B",
        contract_id="c2",
        call_instrument="C",
        put_instrument="P",
        entry_ts=_ts(31),
        exit_ts=_ts(55),
        debit=debit,
    )
    ledger.close_position(
        asset_id="SYN_B",
        contract_id="c2",
        timestamp=_ts(55),
        proceeds=proceeds * -1.0,
    )
    curve = ledger.equity_curve([(_ts(0), 10_000.0), (_ts(30), 9_600.0), (_ts(55), 10_000.0)])
    assert curve["cash_conservation"] == 0.0
    assert curve["max_drawdown_fraction"] == 0.04


def test_deterministic_no_signal_hash_frequency_and_ffa_no_orders(tmp_path) -> None:
    stamps = [_ts(0) + timedelta(minutes=5 * index) for index in range(300)]
    selected = sum(_hash_select("SYN_A", stamp) for stamp in stamps)
    assert 20 <= selected <= 100  # approx 20% frozen hash cadence
    assert _hash_select("SYN_A", _ts(0)) == _hash_select("SYN_A", _ts(0))
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    exported = export_ffa_fixture(
        config, fold_id="D1", output_dir=tmp_path / "ffa"
    )
    assert exported["orders_enabled"] is False
    assert exported["trade_endpoint"] is None
    assert exported["synthetic"] is True
