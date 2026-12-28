"""Chronological cash, risk and position ledger for synthetic replay (doc 10)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ..exceptions import ValidationError


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValidationError("timestamp must include timezone")
    return value.astimezone(UTC)


@dataclass
class Position:
    asset_id: str
    contract_id: str
    entry_ts: datetime
    exit_ts: datetime
    debit: float
    call_instrument: str
    put_instrument: str


@dataclass
class CashLedger:
    initial_capital: float
    max_position_fraction: float = 0.05
    max_open_fraction: float = 0.10
    max_positions: int = 2
    max_per_asset: int = 1
    cash: float = field(init=False)
    reserved_premium: float = field(init=False, default=0.0)
    open_positions: list[Position] = field(default_factory=list)
    closed_positions: list[dict[str, Any]] = field(default_factory=list)
    denied_entries: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    last_event_ts: datetime | None = None
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    seen_fill_keys: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.initial_capital)) or self.initial_capital <= 0.0:
            raise ValidationError("initial_capital must be positive finite")
        if not (0.0 < self.max_position_fraction <= 1.0):
            raise ValidationError("max_position_fraction must be in (0,1]")
        if not (0.0 < self.max_open_fraction <= 1.0):
            raise ValidationError("max_open_fraction must be in (0,1]")
        if self.max_positions < 1 or self.max_per_asset < 1:
            raise ValidationError("position limits must be positive")
        self.cash = float(self.initial_capital)

    def equity(self) -> float:
        return float(self.cash + self.reserved_premium)

    def _validate_time(self, timestamp: datetime) -> datetime:
        utc = _ensure_utc(timestamp)
        if self.last_event_ts is not None and utc < self.last_event_ts:
            raise ValidationError("out-of-order ledger event timestamp")
        return utc

    def _fill_key(self, kind: str, asset_id: str, contract_id: str, timestamp: datetime) -> str:
        return f"{kind}:{asset_id}:{contract_id}:{timestamp.isoformat()}"

    def can_open(self, asset_id: str, debit: float) -> tuple[bool, str | None]:
        if not math.isfinite(debit) or debit <= 0.0:
            return False, "invalid_debit"
        max_position = self.initial_capital * self.max_position_fraction
        if debit > max_position:
            return False, "position_risk_limit"
        max_open = self.initial_capital * self.max_open_fraction
        if self.reserved_premium + debit > max_open:
            return False, "total_open_risk_limit"
        if len(self.open_positions) >= self.max_positions:
            return False, "max_positions"
        if sum(1 for pos in self.open_positions if pos.asset_id == asset_id) >= self.max_per_asset:
            return False, "max_per_asset"
        if debit > self.cash:
            return False, "insufficient_cash"
        return True, None

    def open_position(
        self,
        *,
        asset_id: str,
        contract_id: str,
        call_instrument: str,
        put_instrument: str,
        entry_ts: datetime,
        exit_ts: datetime,
        debit: float,
        fees: float = 0.0,
    ) -> dict[str, Any]:
        event_ts = self._validate_time(entry_ts)
        exit_utc = _ensure_utc(exit_ts)
        if exit_utc <= event_ts:
            raise ValidationError("exit must be after entry")
        key = self._fill_key("entry", asset_id, contract_id, event_ts)
        if key in self.seen_fill_keys:
            raise ValidationError("duplicate fill")
        allowed, reason = self.can_open(asset_id, debit)
        if not allowed:
            record = {"asset_id": asset_id, "contract_id": contract_id, "reason": reason}
            self.denied_entries.append(record)
            self.last_event_ts = event_ts
            self.events.append({"type": "ENTRY_DENIED", "ts": event_ts.isoformat(), **record})
            return {"accepted": False, "reason": reason}
        taken = float(debit)
        if taken > self.cash:
            raise ValidationError("cash conservation failure")
        self.cash -= taken
        self.reserved_premium += taken
        self.fees_paid += float(fees)
        self.seen_fill_keys.add(key)
        position = Position(
            asset_id=asset_id,
            contract_id=contract_id,
            entry_ts=event_ts,
            exit_ts=exit_utc,
            debit=taken,
            call_instrument=call_instrument,
            put_instrument=put_instrument,
        )
        self.open_positions.append(position)
        self.last_event_ts = event_ts
        self.events.append(
            {
                "type": "ENTRY",
                "ts": event_ts.isoformat(),
                "asset_id": asset_id,
                "contract_id": contract_id,
                "debit": taken,
            }
        )
        return {"accepted": True, "debit": taken}

    def close_position(
        self,
        *,
        asset_id: str,
        contract_id: str,
        timestamp: datetime,
        proceeds: float,
        unresolved: bool = False,
        exit_fees: float = 0.0,
    ) -> dict[str, Any]:
        event_ts = self._validate_time(timestamp)
        key = self._fill_key("exit", asset_id, contract_id, event_ts)
        if key in self.seen_fill_keys:
            raise ValidationError("duplicate fill")
        position_index = next(
            (
                index
                for index, position in enumerate(self.open_positions)
                if position.asset_id == asset_id
                and position.contract_id == contract_id
            ),
            None,
        )
        if position_index is None:
            raise ValidationError("no matching open position")
        if event_ts < self.open_positions[position_index].entry_ts:
            raise ValidationError("exit before entry")
        if not math.isfinite(proceeds):
            raise ValidationError("proceeds must be finite")
        position = self.open_positions.pop(position_index)
        self.reserved_premium -= position.debit
        self.cash += float(proceeds)
        self.fees_paid += float(exit_fees)
        self.seen_fill_keys.add(key)
        pnl = float(proceeds) - position.debit
        self.realized_pnl += pnl
        record = {
            "asset_id": asset_id,
            "contract_id": contract_id,
            "entry_ts": position.entry_ts.isoformat(),
            "exit_ts": event_ts.isoformat(),
            "entry_debit": position.debit,
            "exit_proceeds": float(proceeds),
            "pnl": pnl,
            "unresolved": bool(unresolved),
        }
        self.closed_positions.append(record)
        self.last_event_ts = event_ts
        self.events.append(
            {
                "type": "EXIT",
                "ts": event_ts.isoformat(),
                "asset_id": asset_id,
                "contract_id": contract_id,
                "proceeds": float(proceeds),
                "pnl": pnl,
                "unresolved": bool(unresolved),
            }
        )
        return {"closed": True, "pnl": pnl, "unresolved": bool(unresolved)}

    def equity_curve(
        self, marks: list[tuple[datetime, float]]
    ) -> dict[str, Any]:
        curve = sorted(marks, key=lambda item: _ensure_utc(item[0]))
        peak = self.initial_capital
        max_drawdown = 0.0
        for timestamp, value in curve:
            _ensure_utc(timestamp)
            if not math.isfinite(float(value)):
                raise ValidationError("equity mark must be finite")
            peak = max(peak, float(value))
            max_drawdown = max(max_drawdown, (peak - float(value)) / peak if peak > 0 else 0.0)
        return {
            "points": len(curve),
            "max_drawdown_fraction": float(max_drawdown),
            "cash_conservation": float(
                self.cash + self.reserved_premium - self.initial_capital - self.realized_pnl
            ),
        }


__all__ = ["CashLedger", "Position"]
