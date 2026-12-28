from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from mjepa.economic.fills import (
    FillConfig,
    straddle_entry_debit,
    straddle_exit_proceeds,
    straddle_pnl,
    stress_leg_quotes,
)
from mjepa.economic.ledger import CashLedger
from mjepa.exceptions import ValidationError


def _utc(hour: int, minute: int = 0) -> datetime:
    return datetime(2025, 1, 6, hour, minute, tzinfo=UTC)


def test_golden_straddle_fill_exact_three_dollars() -> None:
    config = FillConfig(
        multiplier=100,
        slippage_per_share=0.01,
        commission_per_contract_side=0.65,
        other_fee_per_contract_side=0.10,
        quantity=1,
    )
    entry = straddle_entry_debit(2.00, 1.50, config)
    exit_proceeds = straddle_exit_proceeds(2.20, 1.40, config)
    assert entry == pytest.approx(353.50)
    assert exit_proceeds == pytest.approx(356.50)
    assert straddle_pnl(entry, exit_proceeds) == pytest.approx(3.00)
    assert config.fee_per_contract_side == pytest.approx(0.75)


def test_fill_validation_stress_and_missing_quotes() -> None:
    config = FillConfig()
    with pytest.raises(ValidationError, match="strictly positive"):
        straddle_entry_debit(0.0, 1.0, config)
    with pytest.raises(ValidationError, match="non-negative"):
        straddle_entry_debit(2.0, 1.5, config, extra_slippage=-0.01)
    with pytest.raises(ValidationError, match="non-negative"):
        straddle_exit_proceeds(-1.0, 1.0, config)
    with pytest.raises(ValidationError, match="crossed"):
        stress_leg_quotes(2.0, 1.0)
    stressed_bid, stressed_ask = stress_leg_quotes(
        1.0, 2.0, spread_multiplier=2.0, extra_slippage=0.05
    )
    assert stressed_bid == pytest.approx(0.45)
    assert stressed_ask == pytest.approx(2.55)
    # Double half-spread plus extra slippage on entry/exit.
    stressed_entry = straddle_entry_debit(
        stressed_ask, stressed_ask, config, extra_fee_per_contract_side=0.15
    )
    assert stressed_entry > straddle_entry_debit(2.0, 2.0, config)
    with pytest.raises(ValidationError, match="positive"):
        FillConfig(multiplier=0).validate()


def test_cash_ledger_risk_duplicate_ordering_and_conservation() -> None:
    ledger = CashLedger(
        initial_capital=10_000.0,
        max_position_fraction=0.05,
        max_open_fraction=0.10,
        max_positions=2,
        max_per_asset=1,
    )
    opened = ledger.open_position(
        asset_id="SYN_A",
        contract_id="trade-a",
        call_instrument="c",
        put_instrument="p",
        entry_ts=_utc(15, 0),
        exit_ts=_utc(15, 30),
        debit=353.50,
    )
    assert opened["accepted"] is True
    assert ledger.cash == pytest.approx(10_000.0 - 353.50)
    assert ledger.reserved_premium == pytest.approx(353.50)
    with pytest.raises(ValidationError, match="duplicate"):
        ledger.open_position(
            asset_id="SYN_A",
            contract_id="trade-a",
            call_instrument="c",
            put_instrument="p",
            entry_ts=_utc(15, 0),
            exit_ts=_utc(15, 30),
            debit=353.50,
        )
    same_asset = ledger.open_position(
        asset_id="SYN_A",
        contract_id="trade-b",
        call_instrument="c",
        put_instrument="p",
        entry_ts=_utc(15, 5),
        exit_ts=_utc(15, 35),
        debit=100.0,
    )
    assert same_asset["accepted"] is False
    assert same_asset["reason"] == "max_per_asset"
    too_large = ledger.open_position(
        asset_id="SYN_B",
        contract_id="trade-large",
        call_instrument="c",
        put_instrument="p",
        entry_ts=_utc(15, 5),
        exit_ts=_utc(15, 35),
        debit=600.0,
    )
    assert too_large["accepted"] is False
    assert too_large["reason"] == "position_risk_limit"
    second = ledger.open_position(
        asset_id="SYN_B",
        contract_id="trade-c",
        call_instrument="c",
        put_instrument="p",
        entry_ts=_utc(15, 5),
        exit_ts=_utc(15, 35),
        debit=353.50,
    )
    assert second["accepted"] is True
    third = ledger.open_position(
        asset_id="SYN_C",
        contract_id="trade-d",
        call_instrument="c",
        put_instrument="p",
        entry_ts=_utc(15, 10),
        exit_ts=_utc(15, 40),
        debit=100.0,
    )
    assert third["accepted"] is False
    assert third["reason"] == "max_positions"
    closed = ledger.close_position(
        asset_id="SYN_A",
        contract_id="trade-a",
        timestamp=_utc(15, 30),
        proceeds=356.50,
    )
    assert closed["pnl"] == pytest.approx(3.0)
    with pytest.raises(ValidationError, match="duplicate"):
        ledger.close_position(
            asset_id="SYN_A",
            contract_id="trade-a",
            timestamp=_utc(15, 30),
            proceeds=356.50,
        )
    with pytest.raises(ValidationError, match="out-of-order"):
        ledger.close_position(
            asset_id="SYN_B",
            contract_id="trade-c",
            timestamp=_utc(15, 20),
            proceeds=0.0,
        )
    unresolved = ledger.close_position(
        asset_id="SYN_B",
        contract_id="trade-c",
        timestamp=_utc(15, 30),
        proceeds=0.0,
        unresolved=True,
    )
    assert unresolved["pnl"] == pytest.approx(-353.50)
    assert ledger.reserved_premium == pytest.approx(0.0)
    curve = ledger.equity_curve(
        [(_utc(15, 0), 10_000.0), (_utc(15, 30), 9_649.50)]
    )
    assert curve["cash_conservation"] == pytest.approx(0.0)
    assert curve["max_drawdown_fraction"] > 0.0
    with pytest.raises(ValidationError, match="initial_capital"):
        CashLedger(initial_capital=0.0)


def test_ledger_capital_and_open_risk_limits() -> None:
    ledger = CashLedger(
        initial_capital=1_000.0,
        max_position_fraction=0.05,
        max_open_fraction=0.10,
    )
    # Debit 49 <= 50 position cap; second 49 causes open 98 <= 100; third exceeds.
    outcomes = []
    for index, asset in enumerate(("SYN_A", "SYN_B", "SYN_C")):
        outcomes.append(
            ledger.open_position(
                asset_id=asset,
                contract_id=f"t-{asset}",
                call_instrument="c",
                put_instrument="p",
                entry_ts=_utc(15, 0) + timedelta(minutes=index),
                exit_ts=_utc(16, 0),
                debit=49.0,
            )
        )
    assert outcomes[0]["accepted"] is True
    assert outcomes[1]["accepted"] is True
    assert outcomes[2]["accepted"] is False
    assert outcomes[2]["reason"] == "total_open_risk_limit"
    assert len(ledger.open_positions) == 2
