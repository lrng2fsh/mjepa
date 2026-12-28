"""Synthetic-only historical quote replay and bounded straddle ledger (M10)."""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from ..config import config_raw
from ..data.calendar import decision_times, session_bounds_open_close
from ..data.ingest import canonical_store_for_config
from ..exceptions import ConfigError, RightsError
from ..provenance import atomic_write_json, sha256_file
from ..types import LoadedConfig
from .ffa import export_ffa_fixture
from .fills import (
    FillConfig,
    straddle_entry_debit,
    straddle_exit_proceeds,
)
from .ledger import CashLedger

SECONDS_PER_YEAR = 31_536_000.0
HORIZON_SECONDS = 30 * 60.0


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _dt_key(value: datetime) -> float:
    return _ensure_utc(value).timestamp()


class _QuoteIndex:
    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            event_ts = row.get("event_ts")
            if not isinstance(event_ts, datetime):
                continue
            grouped.setdefault(str(row["instrument_id"]), []).append(dict(row))
        self.rows: dict[str, list[dict[str, Any]]] = {}
        self.times: dict[str, list[float]] = {}
        for instrument_id, items in grouped.items():
            items.sort(key=lambda item: _ensure_utc(item["event_ts"]))
            self.rows[instrument_id] = items
            self.times[instrument_id] = [_dt_key(item["event_ts"]) for item in items]

    def as_of(self, instrument_id: str, scheduled: datetime) -> dict[str, Any] | None:
        items = self.rows.get(instrument_id)
        if not items:
            return None
        key = _dt_key(scheduled)
        index = bisect_right(self.times[instrument_id], key) - 1
        if index < 0:
            return None
        row = items[index]
        available_ts = row.get("available_ts")
        if not isinstance(available_ts, datetime) or _ensure_utc(available_ts) > scheduled:
            return None
        return row


def _valid_quote(
    quote: Mapping[str, Any] | None,
    *,
    scheduled: datetime,
    max_age_seconds: float = 300.0,
    max_spread_relative: float = 0.15,
) -> tuple[bool, str | None]:
    if quote is None:
        return False, "missing_quote"
    if int(quote.get("quality_flags", 0)) != 0:
        return False, "quality_flag"
    bid = quote.get("bid")
    ask = quote.get("ask")
    if not isinstance(bid, (int, float)) or not isinstance(ask, (int, float)):
        return False, "missing_bid_ask"
    bid_value = float(bid)
    ask_value = float(ask)
    if not (math.isfinite(bid_value) and math.isfinite(ask_value)):
        return False, "nonfinite_quote"
    if bid_value <= 0.0 or ask_value <= 0.0 or ask_value < bid_value:
        return False, "invalid_bid_ask"
    bid_size = quote.get("bid_size")
    ask_size = quote.get("ask_size")
    if bid_size is None or ask_size is None:
        return False, "missing_size"
    if int(bid_size) < 1 or int(ask_size) < 1:
        return False, "insufficient_size"
    quote_event_ts = quote.get("quote_event_ts")
    if not isinstance(quote_event_ts, datetime):
        return False, "missing_quote_time"
    age = (_ensure_utc(scheduled) - _ensure_utc(quote_event_ts)).total_seconds()
    if age < 0.0 or age > max_age_seconds:
        return False, "stale_or_future_quote"
    mid = 0.5 * (bid_value + ask_value)
    spread_relative = (ask_value - bid_value) / mid
    if spread_relative > max_spread_relative:
        return False, "spread_too_wide"
    return True, None


def _mid(quote: Mapping[str, Any]) -> float:
    return 0.5 * (float(quote["bid"]) + float(quote["ask"]))


class _OptionSelection:
    def __init__(
        self,
        *,
        asset_id: str,
        session_date: str,
        instruments: Sequence[Mapping[str, Any]],
        quotes: _QuoteIndex,
        greeks: _QuoteIndex,
        bars: Sequence[Mapping[str, Any]],
        fill_cfg: FillConfig,
        max_quote_age_seconds: float = 300.0,
        max_spread_relative: float = 0.15,
    ) -> None:
        self.asset_id = asset_id
        self.session_date = session_date
        self.instruments = [dict(row) for row in instruments if row.get("asset_class") == "option"]
        self.quotes = quotes
        self.greeks = greeks
        self.bars = sorted(
            [dict(row) for row in bars if isinstance(row.get("event_ts"), datetime)],
            key=lambda row: _ensure_utc(row["event_ts"]),
        )
        self.fill_cfg = fill_cfg
        self.max_quote_age_seconds = max_quote_age_seconds
        self.max_spread_relative = max_spread_relative

    def underlying_close_as_of(self, timestamp: datetime) -> float | None:
        latest = None
        for row in self.bars:
            event_ts = _ensure_utc(row["event_ts"])
            available_ts = row.get("available_ts")
            if event_ts > timestamp:
                break
            if isinstance(available_ts, datetime) and _ensure_utc(available_ts) > timestamp:
                continue
            close = row.get("close")
            if isinstance(close, (int, float)) and math.isfinite(float(close)) and float(close) > 0:
                latest = float(close)
        return latest

    def select_straddle(
        self,
        *,
        decision_ts: datetime,
        quote_ts: datetime,
    ) -> dict[str, Any] | None:
        """Select nearest eligible expiry and nearest strike with valid quotes as-of quote_ts."""

        decision = _ensure_utc(decision_ts)
        scheduled = _ensure_utc(quote_ts)
        spot = self.underlying_close_as_of(decision)
        if spot is None:
            return None
        eligible: list[dict[str, Any]] = []
        for instrument in self.instruments:
            expiry = instrument.get("expiry_ts")
            if not isinstance(expiry, datetime):
                continue
            expiry_utc = _ensure_utc(expiry)
            tte_days = (expiry_utc - decision).total_seconds() / 86_400.0
            if not (7.0 <= tte_days <= 21.0):
                continue
            effective_from = instrument.get("effective_from")
            effective_to = instrument.get("effective_to")
            if isinstance(effective_from, datetime) and _ensure_utc(effective_from) > scheduled:
                continue
            if isinstance(effective_to, datetime) and _ensure_utc(effective_to) < scheduled:
                continue
            if not bool(instrument.get("standard_only", False)):
                continue
            if int(instrument["multiplier"]) != self.fill_cfg.multiplier:
                continue
            if instrument.get("right") not in {"C", "P"}:
                continue
            if instrument.get("strike_mills") is None:
                continue
            eligible.append(instrument)
        if not eligible:
            return None
        expiry_values = sorted(
            {_ensure_utc(item["expiry_ts"]) for item in eligible},
            key=lambda value: ((value - decision).total_seconds(), value),
        )
        chosen_expiry = expiry_values[0]
        by_strike: dict[int, dict[str, dict[str, Any]]] = {}
        for instrument in eligible:
            if _ensure_utc(instrument["expiry_ts"]) != chosen_expiry:
                continue
            strike = int(instrument["strike_mills"])
            by_strike.setdefault(strike, {})[str(instrument["right"])] = instrument
        candidates: list[
            tuple[
                float,
                int,
                dict[str, Any],
                dict[str, Any],
                dict[str, Any],
                dict[str, Any],
            ]
        ] = []
        for strike, pair in by_strike.items():
            if "C" not in pair or "P" not in pair:
                continue
            call = pair["C"]
            put = pair["P"]
            call_quote = self.quotes.as_of(str(call["instrument_id"]), scheduled)
            put_quote = self.quotes.as_of(str(put["instrument_id"]), scheduled)
            call_valid, _ = _valid_quote(
                call_quote,
                scheduled=scheduled,
                max_age_seconds=self.max_quote_age_seconds,
                max_spread_relative=self.max_spread_relative,
            )
            put_valid, _ = _valid_quote(
                put_quote,
                scheduled=scheduled,
                max_age_seconds=self.max_quote_age_seconds,
                max_spread_relative=self.max_spread_relative,
            )
            if not call_valid or not put_valid or call_quote is None or put_quote is None:
                continue
            strike_price = strike / 1000.0
            distance = abs(math.log(strike_price / spot))
            candidates.append((distance, strike, call, put, call_quote, put_quote))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        distance, strike, call, put, call_quote, put_quote = candidates[0]
        call_iv = self._iv_as_of(str(call["instrument_id"]), decision)
        put_iv = self._iv_as_of(str(put["instrument_id"]), decision)
        return {
            "asset_id": self.asset_id,
            "session_date": self.session_date,
            "decision_ts": decision,
            "quote_ts": scheduled,
            "expiry_ts": chosen_expiry,
            "strike_mills": strike,
            "call_instrument": str(call["instrument_id"]),
            "put_instrument": str(put["instrument_id"]),
            "call_quote": dict(call_quote),
            "put_quote": dict(put_quote),
            "call_iv": call_iv,
            "put_iv": put_iv,
            "distance": distance,
            "spot": spot,
        }

    def _iv_as_of(self, instrument_id: str, timestamp: datetime) -> float | None:
        row = self.greeks.as_of(instrument_id, timestamp)
        if row is None:
            return None
        value = row.get("IV")
        if (
            isinstance(value, (int, float))
            and math.isfinite(float(value))
            and 0.0 < float(value) < 20.0
        ):
            return float(value)
        return None


def _load_session_selection(
    store: Any,
    config: LoadedConfig,
    *,
    asset_id: str,
    session_date: str,
    instruments: Sequence[Mapping[str, Any]],
    fill_cfg: FillConfig,
) -> _OptionSelection:
    raw = config_raw(config)
    data_cfg = raw["data"]
    assert isinstance(data_cfg, Mapping)
    quote_rows = store.read_table("option_quotes", asset_id=asset_id, session_date=session_date)
    greek_rows = store.read_table("option_greeks", asset_id=asset_id, session_date=session_date)
    bar_rows = store.read_table("underlying_bars", asset_id=asset_id, session_date=session_date)
    return _OptionSelection(
        asset_id=asset_id,
        session_date=session_date,
        instruments=instruments,
        quotes=_QuoteIndex(quote_rows),
        greeks=_QuoteIndex(greek_rows),
        bars=bar_rows,
        fill_cfg=fill_cfg,
        max_quote_age_seconds=float(data_cfg["max_quote_age_seconds"]),
    )


def _signal_ratio(
    selection: Mapping[str, Any], predicted_log_rv: float
) -> float | None:
    call_iv = selection.get("call_iv")
    put_iv = selection.get("put_iv")
    if not isinstance(call_iv, (int, float)) or not isinstance(put_iv, (int, float)):
        return None
    avg_iv = 0.5 * (float(call_iv) + float(put_iv))
    if avg_iv <= 0.0 or not math.isfinite(avg_iv):
        return None
    predicted_rv = math.exp(float(predicted_log_rv))
    implied_variance = (avg_iv * avg_iv) * (HORIZON_SECONDS / SECONDS_PER_YEAR)
    if implied_variance <= 0.0 or not math.isfinite(implied_variance):
        return None
    ratio = predicted_rv / implied_variance
    return ratio if math.isfinite(ratio) and ratio > 0.0 else None


def _hash_select(asset_id: str, decision_ts: datetime, rate: float = 0.20) -> bool:
    digest = hashlib.sha256(
        f"{asset_id}|{_ensure_utc(decision_ts).isoformat()}|no-signal-v1".encode()
    ).hexdigest()
    value = int(digest[:8], 16) / float(0xFFFFFFFF)
    return value < rate


def _prediction_file(
    config: LoadedConfig, fold_id: str, model_key: str
) -> Path:
    model_id, variant = model_key.split(":", 1)
    return (
        config.artifact_dir
        / f"{fold_id}_baseline_synthetic"
        / "models"
        / model_id
        / variant
        / "predictions.parquet"
    )


def _load_predictions(
    config: LoadedConfig, fold_id: str, model_key: str
) -> dict[str, list[dict[str, Any]]]:
    path = _prediction_file(config, fold_id, model_key)
    if not path.is_file():
        raise ConfigError(f"prediction file missing for economic replay: {path}")
    rows = [dict(row) for row in pq.read_table(path).to_pylist()]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["role"]), []).append(row)
    for role_rows in grouped.values():
        role_rows.sort(
            key=lambda row: (
                _ensure_utc(row["decision_ts"]),
                str(row["asset_id"]),
            )
        )
    return grouped


def _build_policy_trades(
    *,
    config: LoadedConfig,
    fold_id: str,
    model_key: str,
    policy: str,
    store: Any,
    instruments: dict[str, list[dict[str, Any]]],
    selection_cache: dict[tuple[str, str], _OptionSelection],
    fill_cfg: FillConfig,
    threshold: float | None,
) -> dict[str, Any]:
    rows_by_role = _load_predictions(config, fold_id, model_key)
    eval_rows = rows_by_role.get("evaluation", [])
    if policy == "model":
        if threshold is None:
            return {"trades": [], "eligible": 0, "signal_selected": 0, "skipped": Counter({})}
    selected_trades: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    eligible_count = 0
    signal_count = 0
    for row in eval_rows:
        asset_id = str(row["asset_id"])
        session_date = str(row["session_date"])
        decision_ts = _ensure_utc(row["decision_ts"])
        cache_key = (asset_id, session_date)
        selection = selection_cache.get(cache_key)
        if selection is None:
            selection = _load_session_selection(
                store,
                config,
                asset_id=asset_id,
                session_date=session_date,
                instruments=instruments.get(asset_id, []),
                fill_cfg=fill_cfg,
            )
            selection_cache[cache_key] = selection
        entry_ts = decision_ts + timedelta(minutes=5)
        exit_ts = decision_ts + timedelta(minutes=30)
        open_ts, close_ts = session_bounds_open_close(session_date)
        if entry_ts > close_ts - timedelta(minutes=35) or exit_ts > close_ts:
            skipped["entry_after_cutoff_or_exit_crosses_close"] += 1
            continue
        if entry_ts < open_ts:
            skipped["entry_before_open"] += 1
            continue
        decision_selection = selection.select_straddle(
            decision_ts=decision_ts, quote_ts=decision_ts
        )
        if decision_selection is None:
            skipped["no_eligible_decision_straddle"] += 1
            continue
        eligible_count += 1
        if policy == "model":
            ratio = _signal_ratio(decision_selection, float(row["q50"]))
            if ratio is None or threshold is None or not (ratio > threshold):
                skipped["signal_below_threshold"] += 1
                continue
        elif policy == "no_signal":
            if not _hash_select(asset_id, decision_ts, rate=0.20):
                skipped["hash_not_selected"] += 1
                continue
        signal_count += 1
        entry_selection = selection.select_straddle(
            decision_ts=decision_ts, quote_ts=entry_ts
        )
        if entry_selection is None:
            skipped["no_valid_entry_straddle"] += 1
            continue
        call_entry = entry_selection["call_quote"]
        put_entry = entry_selection["put_quote"]
        entry_debit = straddle_entry_debit(
            float(call_entry["ask"]),
            float(put_entry["ask"]),
            fill_cfg,
        )
        exit_selection = None
        exit_attempt = exit_ts
        search_times = [exit_ts]
        grid = decision_times(session_date, interval_minutes=5)
        for candidate_ts in grid:
            if exit_ts < candidate_ts <= close_ts:
                search_times.append(candidate_ts)
        for attempt_ts in search_times:
            if attempt_ts > close_ts:
                break
            candidate = selection.select_straddle(
                decision_ts=decision_ts, quote_ts=attempt_ts
            )
            if candidate is not None and (
                candidate["call_instrument"] == entry_selection["call_instrument"]
                and candidate["put_instrument"] == entry_selection["put_instrument"]
            ):
                exit_selection = candidate
                exit_attempt = attempt_ts
                break
        if exit_selection is not None:
            call_exit = exit_selection["call_quote"]
            put_exit = exit_selection["put_quote"]
            exit_proceeds = straddle_exit_proceeds(
                float(call_exit["bid"]),
                float(put_exit["bid"]),
                fill_cfg,
            )
            unresolved = False
        else:
            exit_proceeds = 0.0
            unresolved = True
        contract_id = (
            f"{asset_id}:{entry_selection['call_instrument']}:"
            f"{entry_selection['put_instrument']}:{decision_ts.isoformat()}"
        )
        selected_trades.append(
            {
                "asset_id": asset_id,
                "session_date": session_date,
                "decision_ts": decision_ts,
                "entry_ts": entry_ts,
                "exit_ts": exit_attempt,
                "contract_id": contract_id,
                "call_instrument": entry_selection["call_instrument"],
                "put_instrument": entry_selection["put_instrument"],
                "entry_debit": entry_debit,
                "exit_proceeds": exit_proceeds,
                "unresolved": unresolved,
                "synthetic": True,
            }
        )
    return {
        "trades": selected_trades,
        "eligible": eligible_count,
        "signal_selected": signal_count,
        "skipped": skipped,
    }


def _simulate_policy(
    *,
    assets: list[str],
    candidate_trades: list[dict[str, Any]],
    eval_days: list[str],
    economic_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    capital = float(economic_cfg["capital_usd"])
    ledger = CashLedger(
        initial_capital=capital,
        max_position_fraction=float(economic_cfg["max_position_fraction"]),
        max_open_fraction=float(economic_cfg["max_open_fraction"]),
        max_positions=int(economic_cfg["max_positions"]),
        max_per_asset=int(economic_cfg["max_per_asset"]),
    )
    events: list[tuple[float, int, str, dict[str, Any]]] = []
    for trade in candidate_trades:
        events.append(
            (
                _dt_key(trade["entry_ts"]),
                1,
                str(trade["asset_id"]),
                {"type": "entry", "trade": trade},
            )
        )
        events.append(
            (
                _dt_key(trade["exit_ts"]),
                0,
                str(trade["asset_id"]),
                {"type": "exit", "trade": trade},
            )
        )
    events.sort(key=lambda item: (item[0], item[1], item[2], item[3]["trade"]["contract_id"]))
    accepted: dict[str, dict[str, Any]] = {}
    daily: dict[str, float] = {day: 0.0 for day in eval_days}
    for _timestamp, _, _, event in events:
        trade = event["trade"]
        if event["type"] == "entry":
            outcome = ledger.open_position(
                asset_id=str(trade["asset_id"]),
                contract_id=str(trade["contract_id"]),
                call_instrument=str(trade["call_instrument"]),
                put_instrument=str(trade["put_instrument"]),
                entry_ts=trade["entry_ts"],
                exit_ts=trade["exit_ts"],
                debit=float(trade["entry_debit"]),
            )
            if outcome["accepted"]:
                accepted[str(trade["contract_id"])] = trade
        else:
            if str(trade["contract_id"]) not in accepted:
                continue
            outcome = ledger.close_position(
                asset_id=str(trade["asset_id"]),
                contract_id=str(trade["contract_id"]),
                timestamp=trade["exit_ts"],
                proceeds=float(trade["exit_proceeds"]),
                unresolved=bool(trade["unresolved"]),
            )
            if outcome["closed"]:
                day = str(trade["exit_ts"].date().isoformat())
                if day in daily:
                    daily[day] += float(outcome["pnl"])
                else:
                    daily[day] = float(outcome["pnl"])
    pnls = [float(item["pnl"]) for item in ledger.closed_positions]
    wins = [value for value in pnls if value > 0.0]
    losses = [value for value in pnls if value < 0.0]
    profit_factor = (
        float(sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0.0 else None
    )
    equity_marks = []
    running_cash = capital
    for day in sorted(eval_days):
        running_cash += daily.get(day, 0.0)
        equity_marks.append(
            (
                datetime.fromisoformat(day).replace(tzinfo=UTC),
                running_cash,
            )
        )
    curve = ledger.equity_curve(equity_marks)
    daily_series_hash = hashlib.sha256(
        json.dumps(
            [[day, float(daily.get(day, 0.0))] for day in sorted(eval_days)],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "trade_count": len(ledger.closed_positions),
        "candidate_count": len(candidate_trades),
        "denied_entries": ledger.denied_entries,
        "unresolved_exits": sum(
            1 for row in ledger.closed_positions if bool(row["unresolved"])
        ),
        "total_pnl": float(sum(pnls)),
        "hit_rate": float(len(wins) / len(pnls)) if pnls else None,
        "mean_pnl": float(np.mean(pnls)) if pnls else None,
        "median_pnl": float(np.median(pnls)) if pnls else None,
        "profit_factor": profit_factor,
        "max_tail_loss": float(min(pnls)) if pnls else None,
        "fees_paid": float(ledger.fees_paid),
        "daily_pnl": {day: float(daily.get(day, 0.0)) for day in sorted(eval_days)},
        "daily_series_sha256": daily_series_hash,
        "return_on_capital": float(sum(pnls) / capital),
        "max_drawdown_fraction": curve["max_drawdown_fraction"],
        "cash_conservation_residual": curve["cash_conservation"],
        "idle_days": sum(1 for value in daily.values() if value == 0.0),
        "trades": ledger.closed_positions,
        "synthetic": True,
        "scientific_pass": False,
    }


def run_synthetic_economic_replay(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError(
            "real-data economic replay requires G0/rights, frozen champion and explicit approval"
        )
    raw = config_raw(config)
    economic_cfg = raw["economic"]
    evaluation_cfg = raw["evaluation"]
    assert isinstance(economic_cfg, Mapping)
    assert isinstance(evaluation_cfg, Mapping)
    fill_cfg = FillConfig(
        multiplier=int(raw["data"]["standard_multiplier"]),
        slippage_per_share=float(economic_cfg["slippage_per_share"]),
        commission_per_contract_side=float(economic_cfg["commission_per_contract_side"]),
        other_fee_per_contract_side=float(economic_cfg["other_fee_per_contract_side"]),
    )
    store = canonical_store_for_config(
        config, provider="synthetic", synthetic=True, rights_scope_id="synthetic-local"
    )
    instruments_rows = store.read_table("instruments")
    instruments: dict[str, list[dict[str, Any]]] = {}
    for row in instruments_rows:
        if row.get("asset_class") == "option":
            instruments.setdefault(str(row["asset_id"]), []).append(row)
    # Collect assets from prediction rows instead of hidden state.
    signal_model = "B2_ridge:full"
    baseline_model = "B0:all"
    rows_by_role = _load_predictions(config, fold_id, signal_model)
    eval_rows = rows_by_role.get("evaluation", [])
    if not eval_rows:
        raise ConfigError("no evaluation prediction rows for economic replay")
    assets = sorted({str(row["asset_id"]) for row in eval_rows})
    eval_days = sorted({str(row["session_date"]) for row in eval_rows})
    selection_cache: dict[tuple[str, str], _OptionSelection] = {}
    # Train-only threshold per model; calibration must be calibrated.
    model_info: dict[str, dict[str, Any]] = {}
    for model_key in (signal_model, baseline_model):
        try:
            role_rows = _load_predictions(config, fold_id, model_key)
        except ConfigError:
            model_info[model_key] = {"threshold": None, "reason": "predictions_missing"}
            continue
        all_rows = role_rows.get("train", []) + role_rows.get("evaluation", [])
        calibrated = bool(all_rows) and all(
            str(row.get("calibration_status", "")) == "calibrated" for row in all_rows
        )
        if not calibrated:
            model_info[model_key] = {"threshold": None, "reason": "calibration_void"}
            continue
        ratios: list[float] = []
        for row in role_rows.get("train", []):
            asset_id = str(row["asset_id"])
            session_date = str(row["session_date"])
            decision_ts = _ensure_utc(row["decision_ts"])
            key = (asset_id, session_date)
            selection = selection_cache.get(key)
            if selection is None:
                selection = _load_session_selection(
                    store,
                    config,
                    asset_id=asset_id,
                    session_date=session_date,
                    instruments=instruments.get(asset_id, []),
                    fill_cfg=fill_cfg,
                )
                selection_cache[key] = selection
            decision_straddle = selection.select_straddle(
                decision_ts=decision_ts, quote_ts=decision_ts
            )
            if decision_straddle is None:
                continue
            ratio = _signal_ratio(decision_straddle, float(row["q50"]))
            if ratio is not None:
                ratios.append(ratio)
        if len(ratios) < 200:
            model_info[model_key] = {
                "threshold": None,
                "reason": "insufficient_train_signals",
                "train_signal_count": len(ratios),
            }
        else:
            model_info[model_key] = {
                "threshold": float(np.quantile(ratios, 0.80, method="linear")),
                "reason": None,
                "train_signal_count": len(ratios),
            }
    policies: dict[str, dict[str, Any]] = {}
    # Always enter and no-signal use deterministic eligibility cadence.
    always_built = _build_policy_trades(
        config=config,
        fold_id=fold_id,
        model_key=signal_model,
        policy="always_enter",
        store=store,
        instruments=instruments,
        selection_cache=selection_cache,
        fill_cfg=fill_cfg,
        threshold=None,
    )
    no_signal_built = _build_policy_trades(
        config=config,
        fold_id=fold_id,
        model_key=signal_model,
        policy="no_signal",
        store=store,
        instruments=instruments,
        selection_cache=selection_cache,
        fill_cfg=fill_cfg,
        threshold=None,
    )
    for name, built in (
        ("always_enter", always_built),
        ("no_signal", no_signal_built),
    ):
        simulation = _simulate_policy(
            assets=assets,
            candidate_trades=built["trades"],
            eval_days=eval_days,
            economic_cfg=economic_cfg,
        )
        policies[name] = {
            **simulation,
            "eligible": built["eligible"],
            "signal_selected": built["signal_selected"],
            "skipped_reasons": dict(built["skipped"]),
            "threshold": None,
        }
    for model_key, label in ((baseline_model, "B0"), (signal_model, "B2_ridge_full")):
        info = model_info.get(model_key, {"threshold": None, "reason": "missing"})
        threshold = info.get("threshold")
        built = _build_policy_trades(
            config=config,
            fold_id=fold_id,
            model_key=model_key,
            policy="model",
            store=store,
            instruments=instruments,
            selection_cache=selection_cache,
            fill_cfg=fill_cfg,
            threshold=threshold,
        )
        simulation = _simulate_policy(
            assets=assets,
            candidate_trades=built["trades"],
            eval_days=eval_days,
            economic_cfg=economic_cfg,
        )
        policies[label] = {
            **simulation,
            "model_key": model_key,
            "eligible": built["eligible"],
            "signal_selected": built["signal_selected"],
            "skipped_reasons": dict(built["skipped"]),
            "threshold": threshold,
            "threshold_train_signal_count": info.get("train_signal_count"),
            "threshold_reason": info.get("reason"),
        }
    out_dir = config.artifact_dir / f"{fold_id}_economic_synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    ffa_export = export_ffa_fixture(
        config, fold_id=fold_id, output_dir=out_dir / "ffa"
    )
    report = {
        "schema_version": "1.0",
        "status": "INCONCLUSIVE",
        "gate_status": "SYNTHETIC_MECHANICS_ONLY",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "scientific_pass": False,
        "g4_attempted": False,
        "fill_config": {
            "multiplier": fill_cfg.multiplier,
            "slippage_per_share": fill_cfg.slippage_per_share,
            "fee_per_contract_side": fill_cfg.fee_per_contract_side,
        },
        "capital_usd": float(economic_cfg["capital_usd"]),
        "assets": assets,
        "evaluation_days": eval_days,
        "policies": policies,
        "ffa_fixture": ffa_export,
        "notes": [
            "actual synthetic canonical quotes only; no synthetic paths used as fills",
            "no real data, no broker/order API, no G4 claim",
            "entry at t+5m, exit target t+30m; unresolved exits marked zero proceeds",
            "fees/slippage are configured illustrative defaults, not broker quotes",
        ],
    }
    report_path = out_dir / "replay.json"
    atomic_write_json(report_path, report, canonical=True)
    return {
        **report,
        "report_path": str(report_path),
        "report_sha256": sha256_file(report_path),
    }


def build_economic_report(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError(
            "real-data economic report requires G0/rights, frozen champion and review"
        )
    report_path = (
        config.artifact_dir / f"{fold_id}_economic_synthetic" / "replay.json"
    )
    if not report_path.is_file():
        raise ConfigError(
            f"economic replay report missing: {report_path}; run `economic replay` first"
        )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    policies = payload.get("policies", {})
    daily_by_policy: dict[str, dict[str, float]] = {}
    for name, policy in policies.items():
        if isinstance(policy, Mapping) and isinstance(policy.get("daily_pnl"), Mapping):
            daily_by_policy[name] = {
                str(day): float(value)
                for day, value in policy["daily_pnl"].items()
            }
    comparisons: list[dict[str, Any]] = []
    if "always_enter" in daily_by_policy:
        baseline = daily_by_policy["always_enter"]
        from ..evaluation.bootstrap import paired_block_bootstrap

        for name in sorted(daily_by_policy):
            if name == "always_enter":
                continue
            bootstrap = paired_block_bootstrap(
                baseline,
                daily_by_policy[name],
                block_length=int(config.raw["evaluation"]["bootstrap_days"]),  # type: ignore[index]
                resamples=int(config.raw["evaluation"]["bootstrap_resamples"]),  # type: ignore[index]
                seed=int(config.raw["evaluation"]["bootstrap_seed"]),  # type: ignore[index]
                min_days=int(config.raw["evaluation"]["min_eval_sessions"]),  # type: ignore[index]
            )
            comparisons.append(
                {
                    "baseline": "always_enter",
                    "policy": name,
                    "mean_daily_pnl": float(policies[name].get("total_pnl", 0.0)),
                    "bootstrap": bootstrap,
                }
            )
    summary = {
        "schema_version": "1.0",
        "status": "INCONCLUSIVE",
        "gate_status": "SYNTHETIC_MECHANICS_ONLY",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "scientific_pass": False,
        "g4_attempted": False,
        "replay_path": str(report_path),
        "replay_sha256": sha256_file(report_path),
        "policy_summaries": {
            name: {
                "trade_count": policy.get("trade_count"),
                "total_pnl": policy.get("total_pnl"),
                "hit_rate": policy.get("hit_rate"),
                "max_drawdown_fraction": policy.get("max_drawdown_fraction"),
                "unresolved_exits": policy.get("unresolved_exits"),
                "denied_entries": len(policy.get("denied_entries", [])),
                "daily_series_sha256": policy.get("daily_series_sha256"),
            }
            for name, policy in policies.items()
            if isinstance(policy, Mapping)
        },
        "paired_comparisons": comparisons,
        "notes": [
            "synthetic mechanics report only; never G4 or real profitability evidence",
            "aligned daily P&L includes idle days; 19 synthetic eval days <60 so CIs inconclusive",
            "no trades or insufficient sample are reported as inconclusive, not edge",
        ],
    }
    out_path = report_path.parent / "economic_report.json"
    atomic_write_json(out_path, summary, canonical=True)
    return {**summary, "report_path": str(out_path)}


__all__ = ["build_economic_report", "run_synthetic_economic_replay"]
