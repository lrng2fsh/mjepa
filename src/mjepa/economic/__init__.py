"""Synthetic-only economic fills, cash ledger and historical replay (M10)."""

from .fills import (
    FillConfig,
    straddle_entry_debit,
    straddle_exit_proceeds,
    straddle_pnl,
    stress_leg_quotes,
)
from .ledger import CashLedger, Position
from .replay import build_economic_report, run_synthetic_economic_replay

__all__ = [
    "CashLedger",
    "FillConfig",
    "Position",
    "build_economic_report",
    "run_synthetic_economic_replay",
    "straddle_entry_debit",
    "straddle_exit_proceeds",
    "straddle_pnl",
    "stress_leg_quotes",
]
