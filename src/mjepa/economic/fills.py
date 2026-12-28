"""Deterministic long-straddle fills, fees and stress quotes (doc 10)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..exceptions import ValidationError


@dataclass(frozen=True)
class FillConfig:
    multiplier: int = 100
    slippage_per_share: float = 0.01
    commission_per_contract_side: float = 0.65
    other_fee_per_contract_side: float = 0.10
    quantity: int = 1

    @property
    def fee_per_contract_side(self) -> float:
        return float(self.commission_per_contract_side + self.other_fee_per_contract_side)

    def validate(self) -> None:
        if self.multiplier < 1 or self.quantity < 1:
            raise ValidationError("multiplier and quantity must be positive")
        for name, value in (
            ("slippage_per_share", self.slippage_per_share),
            ("commission_per_contract_side", self.commission_per_contract_side),
            ("other_fee_per_contract_side", self.other_fee_per_contract_side),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValidationError(f"{name} must be finite non-negative")


def _finite_nonnegative(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValidationError(f"{field} must be finite non-negative")
    return number


def straddle_entry_debit(
    call_ask: float,
    put_ask: float,
    config: FillConfig | None = None,
    *,
    extra_slippage: float = 0.0,
    extra_fee_per_contract_side: float = 0.0,
) -> float:
    cfg = config or FillConfig()
    cfg.validate()
    ask_call = _finite_nonnegative(call_ask, "call_ask")
    ask_put = _finite_nonnegative(put_ask, "put_ask")
    if ask_call <= 0.0 or ask_put <= 0.0:
        raise ValidationError("entry asks must be strictly positive")
    extra_slip = _finite_nonnegative(extra_slippage, "extra_slippage")
    extra_fee = _finite_nonnegative(
        extra_fee_per_contract_side, "extra_fee_per_contract_side"
    )
    slip = float(cfg.slippage_per_share) + extra_slip
    fee = (cfg.fee_per_contract_side + extra_fee) * 2.0 * cfg.quantity
    return (ask_call + ask_put + 2.0 * slip) * cfg.multiplier * cfg.quantity + fee


def straddle_exit_proceeds(
    call_bid: float,
    put_bid: float,
    config: FillConfig | None = None,
    *,
    extra_slippage: float = 0.0,
    extra_fee_per_contract_side: float = 0.0,
) -> float:
    cfg = config or FillConfig()
    cfg.validate()
    bid_call = _finite_nonnegative(call_bid, "call_bid")
    bid_put = _finite_nonnegative(put_bid, "put_bid")
    extra_slip = _finite_nonnegative(extra_slippage, "extra_slippage")
    extra_fee = _finite_nonnegative(
        extra_fee_per_contract_side, "extra_fee_per_contract_side"
    )
    slip = float(cfg.slippage_per_share) + extra_slip
    sale_call = max(0.0, bid_call - slip)
    sale_put = max(0.0, bid_put - slip)
    fee = (cfg.fee_per_contract_side + extra_fee) * 2.0 * cfg.quantity
    return (sale_call + sale_put) * cfg.multiplier * cfg.quantity - fee


def straddle_pnl(
    entry_debit: float, exit_proceeds: float
) -> float:
    if not math.isfinite(float(entry_debit)) or not math.isfinite(float(exit_proceeds)):
        raise ValidationError("P&L inputs must be finite")
    return float(exit_proceeds) - float(entry_debit)


def stress_leg_quotes(
    bid: float,
    ask: float,
    *,
    spread_multiplier: float = 2.0,
    extra_slippage: float = 0.0,
) -> tuple[float, float]:
    """Apply double-half-spread stress around contemporaneous mid."""

    bid_value = _finite_nonnegative(bid, "bid")
    ask_value = _finite_nonnegative(ask, "ask")
    if ask_value < bid_value:
        raise ValidationError("crossed quote")
    if not math.isfinite(float(spread_multiplier)) or spread_multiplier < 1.0:
        raise ValidationError("spread_multiplier must be >= 1")
    extra = _finite_nonnegative(extra_slippage, "extra_slippage")
    mid = 0.5 * (bid_value + ask_value)
    half = 0.5 * (ask_value - bid_value) * float(spread_multiplier)
    stressed_bid = max(0.0, mid - half - extra)
    stressed_ask = max(0.0, mid + half + extra)
    return stressed_bid, stressed_ask


__all__ = [
    "FillConfig",
    "straddle_entry_debit",
    "straddle_exit_proceeds",
    "straddle_pnl",
    "stress_leg_quotes",
]
