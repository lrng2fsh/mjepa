"""Strict point-in-time as-of selection and snapshot manifests (doc 02)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pyarrow.compute as pc

from ..config import config_raw
from ..exceptions import ConfigError
from ..provenance import canonical_json_sha256, canonical_json_text
from ..types import OPERATOR_RIGHTS_SCOPE, LoadedConfig
from .calendar import decision_times, local_session_date
from .schemas import FEATURE_VERSION, SNAPSHOT_MANIFEST_SCHEMA, format_utc, parse_utc
from .store import CanonicalStore

SNAPSHOT_TABLES = (
    "underlying_bars",
    "option_quotes",
    "option_greeks",
    "open_interest",
    "corporate_actions",
)


def _sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    event_ts = row.get("event_ts")
    available_ts = row.get("available_ts")
    sequence = row.get("sequence", 0)
    revision = str(row.get("source_revision", ""))
    record_hash = str(row.get("record_hash", ""))
    return (
        event_ts if isinstance(event_ts, datetime) else datetime.min.replace(tzinfo=UTC),
        available_ts if isinstance(available_ts, datetime) else datetime.min.replace(tzinfo=UTC),
        int(sequence) if isinstance(sequence, int) else 0,
        revision,
        record_hash,
    )


def _eligible_rows(
    rows: Iterable[Mapping[str, Any]],
    decision_ts: datetime,
    *,
    session_date: str | None = None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        event_ts = row.get("event_ts")
        available_ts = row.get("available_ts")
        if not isinstance(event_ts, datetime) or not isinstance(available_ts, datetime):
            continue
        if event_ts > decision_ts or available_ts > decision_ts:
            continue
        if session_date is not None and row.get("session_date") not in {None, session_date}:
            continue
        selected.append(row)
    return selected


def select_latest_asof(
    rows: Iterable[Mapping[str, Any]],
    decision_ts: datetime,
    *,
    session_date: str | None = None,
    key_field: str | None = None,
) -> dict[str, Any] | None:
    """Latest row with event_ts <= t and available_ts <= t (no future revisions)."""

    eligible = _eligible_rows(rows, decision_ts, session_date=session_date)
    if key_field is not None:
        eligible = [row for row in eligible if row.get(key_field) is not None]
    if not eligible:
        return None
    return max(eligible, key=_sort_key)


def select_latest_by_key(
    rows: Iterable[Mapping[str, Any]],
    decision_ts: datetime,
    *,
    key_field: str,
    session_date: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Latest eligible row per key_field using only information available at t."""

    result: dict[str, dict[str, Any]] = {}
    for row in _eligible_rows(rows, decision_ts, session_date=session_date):
        key = row.get(key_field)
        if not isinstance(key, str) or not key:
            continue
        existing = result.get(key)
        if existing is None or _sort_key(row) > _sort_key(existing):
            result[key] = row
    return result


def _quote_flags(
    row: Mapping[str, Any],
    decision_ts: datetime,
    *,
    max_quote_age_seconds: int,
    standard_only: bool = True,
) -> dict[str, Any]:
    instrument_id = str(row.get("instrument_id", ""))
    bid = row.get("bid")
    ask = row.get("ask")
    structural = (
        isinstance(bid, (int, float))
        and not isinstance(bid, bool)
        and isinstance(ask, (int, float))
        and not isinstance(ask, bool)
        and math.isfinite(float(bid))
        and math.isfinite(float(ask))
        and float(bid) >= 0.0
        and float(ask) > 0.0
        and float(ask) >= float(bid)
        and ((float(bid) + float(ask)) / 2.0) > 0.0
    )
    quote_event_ts = row.get("quote_event_ts")
    age_seconds: float | None = None
    age_unknown = False
    stale = False
    reason: str | None = None
    if quote_event_ts is None:
        age_unknown = True
        reason = "age_unknown"
    elif not isinstance(quote_event_ts, datetime):
        reason = "invalid_quote_timestamp"
    else:
        age_seconds = (decision_ts - quote_event_ts).total_seconds()
        if age_seconds < 0:
            stale = True
            reason = "future_quote_timestamp"
        elif age_seconds > max_quote_age_seconds:
            stale = True
            reason = "stale_quote"
    if not structural:
        reason = "invalid_quote"
    valid_quote = bool(structural and not age_unknown and not stale and reason is None)
    tradable = bool(valid_quote and float(bid) > 0.0)  # type: ignore[arg-type]
    if not standard_only and instrument_id:
        valid_quote = False
        tradable = False
    return {
        "quote_age_seconds": age_seconds,
        "age_unknown": age_unknown,
        "stale": stale,
        "structural_valid": structural,
        "valid": valid_quote,
        "valid_quote": valid_quote,
        "tradable": tradable,
        "reason": reason,
    }


def evaluate_quote_row(
    row: Mapping[str, Any],
    decision_ts: datetime,
    *,
    max_quote_age_seconds: int,
    standard_only: bool = True,
) -> dict[str, Any]:
    """Evaluate quote validity, freshness and tradability at a decision instant."""

    result = dict(row)
    result.update(
        _quote_flags(
            row,
            decision_ts,
            max_quote_age_seconds=max_quote_age_seconds,
            standard_only=standard_only,
        )
    )
    return result


def _greeks_valid(row: Mapping[str, Any]) -> bool:
    required = (
        "IV",
        "delta",
        "gamma",
        "theta",
        "vega",
        "rho",
        "underlying_spot",
        "rate",
        "div_yield",
        "TTE_years",
    )
    for field in required:
        value = row.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)):
            return False
    if (
        float(row["IV"]) <= 0.0
        or float(row["underlying_spot"]) <= 0.0
        or float(row["TTE_years"]) <= 0.0
        or float(row["vega"]) < 0.0
    ):
        return False
    return True


def evaluate_greeks_row(row: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(row)
    valid = _greeks_valid(row)
    result["valid_greeks"] = valid
    result["invalid_reason"] = None if valid else "invalid_greek_values"
    return result


def _partition_hash_map(
    store: CanonicalStore,
    *,
    asset_id: str,
    session_date: str,
) -> str:
    import json

    hashes: dict[str, str] = {}
    for table in SNAPSHOT_TABLES:
        if table == "corporate_actions":
            table_root = store.root / table / asset_id
            manifest_paths = (
                sorted(table_root.glob("*/manifest.json"))
                if table_root.exists()
                else []
            )
        else:
            manifest_paths = [store.partition_manifest_path(table, asset_id, session_date)]
        for manifest_path in manifest_paths:
            if not manifest_path.is_file():
                continue
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("sha256"):
                key = table
                if table == "corporate_actions":
                    key = f"{table}:{payload.get('session_date')}"
                hashes[key] = str(payload["sha256"])
    return canonical_json_text(hashes)


def _snapshot_hash_from_summaries(
    *,
    asset_id: str,
    decision_ts: datetime,
    session_date: str,
    feature_version: str,
    bar_summary: dict[str, Any] | None,
    quote_summaries: list[dict[str, Any]],
    greek_summaries: list[dict[str, Any]],
    oi_summaries: list[dict[str, Any]],
    event_summaries: list[dict[str, Any]],
    latest_available_ts: datetime | None,
    coverage: float,
    stale_count: int,
    validity: bool,
    synthetic: bool,
    rights_scope_id: str,
) -> str:
    payload = {
        "asset_id": asset_id,
        "decision_ts": format_utc(decision_ts),
        "session_date": session_date,
        "feature_version": feature_version,
        "synthetic": synthetic,
        "rights_scope_id": rights_scope_id,
        "latest_available_ts": (
            format_utc(latest_available_ts) if latest_available_ts is not None else None
        ),
        "coverage": coverage,
        "stale_count": stale_count,
        "validity": validity,
        "bar": bar_summary,
        "quotes": quote_summaries,
        "greeks": greek_summaries,
        "open_interest": oi_summaries,
        "events": event_summaries,
    }
    return canonical_json_sha256(payload)


def _bar_summary(bar: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if bar is None:
        return None
    return {
        "record_hash": bar.get("record_hash"),
        "instrument_id": bar.get("instrument_id"),
        "event_ts": format_utc(bar["event_ts"])
        if isinstance(bar.get("event_ts"), datetime)
        else None,
        "available_ts": format_utc(bar["available_ts"])
        if isinstance(bar.get("available_ts"), datetime)
        else None,
    }


def _quote_summary(instrument_id: str, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "instrument_id": instrument_id,
        "record_hash": row.get("record_hash"),
        "valid_quote": bool(row.get("valid_quote")),
        "tradable": bool(row.get("tradable")),
        "stale": bool(row.get("stale")),
        "age_unknown": bool(row.get("age_unknown")),
        "quote_age_seconds": row.get("quote_age_seconds"),
    }


def _greek_summary(instrument_id: str, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "instrument_id": instrument_id,
        "record_hash": row.get("record_hash"),
        "valid_greeks": bool(row.get("valid_greeks")),
    }


def _oi_summary(instrument_id: str, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "instrument_id": instrument_id,
        "record_hash": row.get("record_hash"),
        "open_interest": row.get("open_interest"),
        "oi_available": bool(row.get("oi_available")),
    }


def _event_summary(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "record_hash": row.get("record_hash"),
        "instrument_id": row.get("instrument_id"),
        "available_ts": format_utc(row["available_ts"])
        if isinstance(row.get("available_ts"), datetime)
        else None,
    }


def _eligibility_ts(row: Mapping[str, Any]) -> datetime | None:
    event_ts = row.get("event_ts")
    available_ts = row.get("available_ts")
    if not isinstance(event_ts, datetime) or not isinstance(available_ts, datetime):
        return None
    return max(event_ts, available_ts)


class _IncrementalSingle:
    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        asset_id: str | None,
        session_date: str | None,
    ) -> None:
        entries: list[tuple[datetime, tuple[Any, ...], dict[str, Any]]] = []
        for raw in rows:
            if session_date is not None and raw.get("session_date") not in {None, session_date}:
                continue
            if asset_id is not None and raw.get("asset_id") not in {None, asset_id}:
                continue
            eligible_ts = _eligibility_ts(raw)
            if eligible_ts is None:
                continue
            entries.append((eligible_ts, _sort_key(raw), dict(raw)))
        entries.sort(key=lambda item: (item[0], item[1]))
        self._entries = entries
        self._index = 0
        self._best: dict[str, Any] | None = None

    def advance(self, decision_ts: datetime) -> dict[str, Any] | None:
        while (
            self._index < len(self._entries)
            and self._entries[self._index][0] <= decision_ts
        ):
            _, sort_key, row = self._entries[self._index]
            if self._best is None or sort_key > _sort_key(self._best):
                self._best = row
            self._index += 1
        return self._best


class _IncrementalByKey:
    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        key_field: str,
        asset_id: str | None,
        session_date: str | None,
    ) -> None:
        entries: list[tuple[datetime, tuple[Any, ...], dict[str, Any], str]] = []
        for raw in rows:
            if session_date is not None and raw.get("session_date") not in {None, session_date}:
                continue
            if asset_id is not None and raw.get("asset_id") not in {None, asset_id}:
                continue
            key = raw.get(key_field)
            if not isinstance(key, str) or not key:
                continue
            eligible_ts = _eligibility_ts(raw)
            if eligible_ts is None:
                continue
            entries.append((eligible_ts, _sort_key(raw), dict(raw), key))
        entries.sort(key=lambda item: (item[0], item[1]))
        self._entries = entries
        self._index = 0
        self._best: dict[str, dict[str, Any]] = {}

    def advance(self, decision_ts: datetime) -> dict[str, dict[str, Any]]:
        while (
            self._index < len(self._entries)
            and self._entries[self._index][0] <= decision_ts
        ):
            _, sort_key, row, key = self._entries[self._index]
            existing = self._best.get(key)
            if existing is None or sort_key > _sort_key(existing):
                self._best[key] = row
            self._index += 1
        return self._best


class _IncrementalEvents:
    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        asset_id: str,
    ) -> None:
        entries: list[tuple[datetime, tuple[Any, ...], dict[str, Any]]] = []
        for raw in rows:
            if raw.get("asset_id") != asset_id:
                continue
            available_ts = raw.get("available_ts")
            if not isinstance(available_ts, datetime):
                continue
            entries.append((available_ts, _sort_key(raw), dict(raw)))
        entries.sort(key=lambda item: (item[0], item[1]))
        self._entries = entries
        self._index = 0
        self._current: list[dict[str, Any]] = []

    def advance(self, decision_ts: datetime) -> list[dict[str, Any]]:
        changed = False
        while (
            self._index < len(self._entries)
            and self._entries[self._index][0] <= decision_ts
        ):
            self._current.append(self._entries[self._index][2])
            self._index += 1
            changed = True
        if changed:
            self._current.sort(
                key=lambda row: (_sort_key(row), str(row.get("record_hash", "")))
            )
        return list(self._current)


def _finalize_snapshot(
    *,
    asset_id: str,
    decision_ts: datetime,
    session_date: str,
    feature_version: str,
    bar: dict[str, Any] | None,
    quotes_raw: Mapping[str, dict[str, Any]],
    greeks_raw: Mapping[str, dict[str, Any]],
    oi_raw: Mapping[str, dict[str, Any]],
    events: Sequence[dict[str, Any]],
    max_quote_age_seconds: int,
    synthetic: bool,
    rights_scope_id: str,
    source_partition_hashes: str,
) -> dict[str, Any]:
    if bar is not None and bar.get("asset_id") not in {None, asset_id}:
        bar = None
    quotes = {
        instrument_id: evaluate_quote_row(
            row,
            decision_ts,
            max_quote_age_seconds=max_quote_age_seconds,
        )
        for instrument_id, row in sorted(quotes_raw.items())
        if row.get("asset_id") in {None, asset_id}
    }
    greeks = {
        instrument_id: evaluate_greeks_row(row)
        for instrument_id, row in sorted(greeks_raw.items())
        if row.get("asset_id") in {None, asset_id}
    }
    open_interest = {
        instrument_id: {**row, "oi_available": bool(row.get("open_interest", -1) >= 0)}
        for instrument_id, row in sorted(oi_raw.items())
        if row.get("asset_id") in {None, asset_id}
    }
    event_rows = [dict(row) for row in events]

    valid_quotes = sum(1 for row in quotes.values() if row["valid_quote"])
    stale_count = sum(
        1 for row in quotes.values() if row["stale"] or row["age_unknown"]
    )
    coverage = (valid_quotes / len(quotes)) if quotes else 0.0
    validity = bar is not None
    available_candidates: list[datetime] = []
    for row in [bar, *quotes.values(), *greeks.values(), *open_interest.values()]:
        if row is not None and isinstance(row.get("available_ts"), datetime):
            available_candidates.append(row["available_ts"])
    for event in event_rows:
        if isinstance(event.get("available_ts"), datetime):
            available_candidates.append(event["available_ts"])
    latest_available_ts = max(available_candidates) if available_candidates else None
    body: dict[str, Any] = {
        "asset_id": asset_id,
        "decision_ts": decision_ts,
        "session_date": session_date,
        "feature_version": feature_version,
        "underlying_bar": bar,
        "quotes": quotes,
        "greeks": greeks,
        "open_interest": open_interest,
        "events": event_rows,
        "latest_available_ts": latest_available_ts,
        "coverage": coverage,
        "stale_count": stale_count,
        "validity": validity,
        "synthetic": synthetic,
        "rights_scope_id": rights_scope_id,
    }
    snapshot_hash = _snapshot_hash_from_summaries(
        asset_id=asset_id,
        decision_ts=decision_ts,
        session_date=session_date,
        feature_version=feature_version,
        bar_summary=_bar_summary(bar),
        quote_summaries=[
            _quote_summary(instrument_id, row)
            for instrument_id, row in sorted(quotes.items())
        ],
        greek_summaries=[
            _greek_summary(instrument_id, row)
            for instrument_id, row in sorted(greeks.items())
        ],
        oi_summaries=[
            _oi_summary(instrument_id, row)
            for instrument_id, row in sorted(open_interest.items())
        ],
        event_summaries=[_event_summary(row) for row in event_rows],
        latest_available_ts=latest_available_ts,
        coverage=coverage,
        stale_count=stale_count,
        validity=validity,
        synthetic=synthetic,
        rights_scope_id=rights_scope_id,
    )
    body["source_partition_hashes"] = source_partition_hashes
    body["snapshot_hash"] = snapshot_hash
    return body


def _compute_snapshot(
    *,
    asset_id: str,
    decision_ts: datetime,
    session_date: str,
    feature_version: str,
    bar_rows: Sequence[Mapping[str, Any]],
    quote_rows: Sequence[Mapping[str, Any]],
    greek_rows: Sequence[Mapping[str, Any]],
    oi_rows: Sequence[Mapping[str, Any]],
    action_rows: Sequence[Mapping[str, Any]],
    max_quote_age_seconds: int,
    synthetic: bool,
    rights_scope_id: str,
    source_partition_hashes: str,
) -> dict[str, Any]:
    bar = select_latest_asof(
        bar_rows,
        decision_ts,
        session_date=session_date,
        key_field="instrument_id",
    )
    quotes_raw = select_latest_by_key(
        quote_rows,
        decision_ts,
        key_field="instrument_id",
        session_date=session_date,
    )
    greeks_raw = select_latest_by_key(
        greek_rows,
        decision_ts,
        key_field="instrument_id",
        session_date=session_date,
    )
    oi_raw = select_latest_by_key(
        oi_rows,
        decision_ts,
        key_field="instrument_id",
        session_date=session_date,
    )
    events = [
        dict(row)
        for row in action_rows
        if row.get("asset_id") == asset_id
        and isinstance(row.get("available_ts"), datetime)
        and row["available_ts"] <= decision_ts
    ]
    events.sort(key=lambda row: (_sort_key(row), str(row.get("record_hash", ""))))
    return _finalize_snapshot(
        asset_id=asset_id,
        decision_ts=decision_ts,
        session_date=session_date,
        feature_version=feature_version,
        bar=bar,
        quotes_raw=quotes_raw,
        greeks_raw=greeks_raw,
        oi_raw=oi_raw,
        events=events,
        max_quote_age_seconds=max_quote_age_seconds,
        synthetic=synthetic,
        rights_scope_id=rights_scope_id,
        source_partition_hashes=source_partition_hashes,
    )


def _config_defaults(config: LoadedConfig) -> tuple[int, bool, str]:
    raw = config_raw(config)
    data = raw.get("data")
    if not isinstance(data, Mapping):
        raise ConfigError("config.data is missing")
    max_age = int(data["max_quote_age_seconds"])
    synthetic = raw.get("mode") == "synthetic"
    rights_scope_id = "synthetic-local" if synthetic else OPERATOR_RIGHTS_SCOPE
    return max_age, synthetic, rights_scope_id


def build_session_snapshots(
    store: CanonicalStore,
    config: LoadedConfig,
    asset_id: str,
    session_date: str,
    *,
    feature_version: str = FEATURE_VERSION,
) -> list[dict[str, Any]]:
    """Build all decision-grid snapshots for one asset/session (read partitions once)."""

    max_age, synthetic, rights_scope = _config_defaults(config)
    if store.rights_scope_id:
        rights_scope = store.rights_scope_id
    interval_minutes = int(config.raw["data"]["interval_minutes"])  # type: ignore[index]
    bars = store.read_table("underlying_bars", asset_id=asset_id, session_date=session_date)
    quotes = store.read_table("option_quotes", asset_id=asset_id, session_date=session_date)
    greeks = store.read_table("option_greeks", asset_id=asset_id, session_date=session_date)
    oi_rows = store.read_table("open_interest", asset_id=asset_id, session_date=session_date)
    actions = store.read_table("corporate_actions", asset_id=asset_id)
    hashes = _partition_hash_map(store, asset_id=asset_id, session_date=session_date)
    bar_selector = _IncrementalSingle(
        bars, asset_id=asset_id, session_date=session_date
    )
    quote_selector = _IncrementalByKey(
        quotes,
        key_field="instrument_id",
        asset_id=asset_id,
        session_date=session_date,
    )
    greek_selector = _IncrementalByKey(
        greeks,
        key_field="instrument_id",
        asset_id=asset_id,
        session_date=session_date,
    )
    oi_selector = _IncrementalByKey(
        oi_rows,
        key_field="instrument_id",
        asset_id=asset_id,
        session_date=session_date,
    )
    event_selector = _IncrementalEvents(actions, asset_id=asset_id)
    snapshots: list[dict[str, Any]] = []
    for decision_ts in decision_times(session_date, interval_minutes=interval_minutes):
        snapshots.append(
            _finalize_snapshot(
                asset_id=asset_id,
                decision_ts=decision_ts,
                session_date=session_date,
                feature_version=feature_version,
                bar=bar_selector.advance(decision_ts),
                quotes_raw=quote_selector.advance(decision_ts),
                greeks_raw=greek_selector.advance(decision_ts),
                oi_raw=oi_selector.advance(decision_ts),
                events=event_selector.advance(decision_ts),
                max_quote_age_seconds=max_age,
                synthetic=synthetic,
                rights_scope_id=rights_scope,
                source_partition_hashes=hashes,
            )
        )
    return snapshots


def _manifest_rows_core(
    *,
    asset_id: str,
    session_date: str,
    feature_version: str,
    max_age: int,
    synthetic: bool,
    rights_scope: str,
    interval_minutes: int,
    bars: Sequence[Mapping[str, Any]],
    quotes: Sequence[Mapping[str, Any]],
    greeks: Sequence[Mapping[str, Any]],
    oi_rows: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    hashes: str,
) -> list[dict[str, Any]]:
    bar_selector = _IncrementalSingle(
        bars, asset_id=asset_id, session_date=session_date
    )
    quote_selector = _IncrementalByKey(
        quotes,
        key_field="instrument_id",
        asset_id=asset_id,
        session_date=session_date,
    )
    greek_selector = _IncrementalByKey(
        greeks,
        key_field="instrument_id",
        asset_id=asset_id,
        session_date=session_date,
    )
    oi_selector = _IncrementalByKey(
        oi_rows,
        key_field="instrument_id",
        asset_id=asset_id,
        session_date=session_date,
    )
    event_selector = _IncrementalEvents(actions, asset_id=asset_id)
    schema_version = str(
        SNAPSHOT_MANIFEST_SCHEMA.metadata[b"mjepa.schema_version"].decode()
    )
    rows: list[dict[str, Any]] = []
    for decision_ts in decision_times(session_date, interval_minutes=interval_minutes):
        bar = bar_selector.advance(decision_ts)
        quote_best = quote_selector.advance(decision_ts)
        greek_best = greek_selector.advance(decision_ts)
        oi_best = oi_selector.advance(decision_ts)
        event_best = event_selector.advance(decision_ts)

        quote_summaries: list[dict[str, Any]] = []
        valid_quotes = 0
        stale_count = 0
        available_candidates: list[datetime] = []
        if bar is not None and isinstance(bar.get("available_ts"), datetime):
            available_candidates.append(bar["available_ts"])
        for instrument_id, row in sorted(quote_best.items()):
            flags = _quote_flags(
                row, decision_ts, max_quote_age_seconds=max_age
            )
            if flags["valid_quote"]:
                valid_quotes += 1
            if flags["stale"] or flags["age_unknown"]:
                stale_count += 1
            quote_summaries.append(
                {
                    "instrument_id": instrument_id,
                    "record_hash": row.get("record_hash"),
                    "valid_quote": bool(flags["valid_quote"]),
                    "tradable": bool(flags["tradable"]),
                    "stale": bool(flags["stale"]),
                    "age_unknown": bool(flags["age_unknown"]),
                    "quote_age_seconds": flags["quote_age_seconds"],
                }
            )
            if isinstance(row.get("available_ts"), datetime):
                available_candidates.append(row["available_ts"])
        greek_summaries: list[dict[str, Any]] = []
        for instrument_id, row in sorted(greek_best.items()):
            valid = _greeks_valid(row)
            greek_summaries.append(
                {
                    "instrument_id": instrument_id,
                    "record_hash": row.get("record_hash"),
                    "valid_greeks": valid,
                }
            )
            if isinstance(row.get("available_ts"), datetime):
                available_candidates.append(row["available_ts"])
        oi_summaries: list[dict[str, Any]] = []
        for instrument_id, row in sorted(oi_best.items()):
            oi_available = bool(row.get("open_interest", -1) >= 0)
            oi_summaries.append(
                {
                    "instrument_id": instrument_id,
                    "record_hash": row.get("record_hash"),
                    "open_interest": row.get("open_interest"),
                    "oi_available": oi_available,
                }
            )
            if isinstance(row.get("available_ts"), datetime):
                available_candidates.append(row["available_ts"])
        event_summaries: list[dict[str, Any]] = []
        for row in event_best:
            if isinstance(row.get("available_ts"), datetime):
                available_candidates.append(row["available_ts"])
            event_summaries.append(
                {
                    "record_hash": row.get("record_hash"),
                    "instrument_id": row.get("instrument_id"),
                    "available_ts": format_utc(row["available_ts"])
                    if isinstance(row.get("available_ts"), datetime)
                    else None,
                }
            )
        coverage = (valid_quotes / len(quote_summaries)) if quote_summaries else 0.0
        validity = bar is not None
        latest_available_ts = (
            max(available_candidates) if available_candidates else None
        )
        snapshot_hash = _snapshot_hash_from_summaries(
            asset_id=asset_id,
            decision_ts=decision_ts,
            session_date=session_date,
            feature_version=feature_version,
            bar_summary=_bar_summary(bar),
            quote_summaries=quote_summaries,
            greek_summaries=greek_summaries,
            oi_summaries=oi_summaries,
            event_summaries=event_summaries,
            latest_available_ts=latest_available_ts,
            coverage=coverage,
            stale_count=stale_count,
            validity=validity,
            synthetic=synthetic,
            rights_scope_id=rights_scope,
        )
        rows.append(
            {
                "snapshot_hash": snapshot_hash,
                "asset_id": asset_id,
                "decision_ts": decision_ts,
                "feature_version": feature_version,
                "source_partition_hashes": hashes,
                "latest_available_ts": latest_available_ts,
                "coverage": coverage,
                "stale_count": stale_count,
                "validity": validity,
                "session_id": session_date,
                "schema_version": schema_version,
                "synthetic": synthetic,
                "rights_scope_id": rights_scope,
            }
        )
    return rows


def build_session_manifest_rows(
    store: CanonicalStore,
    config: LoadedConfig,
    asset_id: str,
    session_date: str,
    *,
    feature_version: str = FEATURE_VERSION,
) -> list[dict[str, Any]]:
    """Fast manifest-row path for bulk audit/splits; matches full snapshot hashes."""

    max_age, synthetic, rights_scope = _config_defaults(config)
    if store.rights_scope_id:
        rights_scope = store.rights_scope_id
    interval_minutes = int(config.raw["data"]["interval_minutes"])  # type: ignore[index]
    bars = store.read_table("underlying_bars", asset_id=asset_id, session_date=session_date)
    quotes = store.read_table("option_quotes", asset_id=asset_id, session_date=session_date)
    greeks = store.read_table("option_greeks", asset_id=asset_id, session_date=session_date)
    oi_rows = store.read_table("open_interest", asset_id=asset_id, session_date=session_date)
    actions = store.read_table("corporate_actions", asset_id=asset_id)
    hashes = _partition_hash_map(store, asset_id=asset_id, session_date=session_date)
    return _manifest_rows_core(
        asset_id=asset_id,
        session_date=session_date,
        feature_version=feature_version,
        max_age=max_age,
        synthetic=synthetic,
        rights_scope=rights_scope,
        interval_minutes=interval_minutes,
        bars=bars,
        quotes=quotes,
        greeks=greeks,
        oi_rows=oi_rows,
        actions=actions,
        hashes=hashes,
    )


def write_session_manifest_rows(
    store: CanonicalStore,
    config: LoadedConfig,
    asset_id: str,
    session_date: str,
    *,
    feature_version: str = FEATURE_VERSION,
) -> list[dict[str, Any]]:
    rows = build_session_manifest_rows(
        store,
        config,
        asset_id,
        session_date,
        feature_version=feature_version,
    )
    if rows:
        store.write_table("snapshot_manifest", rows)
    return rows


def _group_table_by_session(table: Any) -> dict[str, list[dict[str, Any]]]:
    if table.num_rows == 0:
        return {}
    import pyarrow as pa

    sort_keys = [("session_date", "ascending")]
    order = pc.sort_indices(table, sort_keys=sort_keys)
    sorted_table: pa.Table = table.take(order)
    session_values: list[Any] = sorted_table["session_date"].to_pylist()
    grouped: dict[str, list[dict[str, Any]]] = {}
    start = 0
    total = len(session_values)
    while start < total:
        current = str(session_values[start])
        end = start + 1
        while end < total and str(session_values[end]) == current:
            end += 1
        grouped[current] = [
            dict(row) for row in sorted_table.slice(start, end - start).to_pylist()
        ]
        start = end
    return grouped


def _hash_lookup(
    store: CanonicalStore,
) -> tuple[dict[tuple[str, str, str], str], dict[str, str]]:
    lookup: dict[tuple[str, str, str], str] = {}
    corp_by_asset: dict[str, list[tuple[str, str]]] = {}
    for manifest in store.list_partitions():
        table = str(manifest.get("table"))
        if table not in SNAPSHOT_TABLES:
            continue
        asset_id = str(manifest.get("asset_id"))
        session_date = str(manifest.get("session_date"))
        digest = str(manifest.get("sha256"))
        if table == "corporate_actions":
            corp_by_asset.setdefault(asset_id, []).append((session_date, digest))
        else:
            lookup[(table, asset_id, session_date)] = digest
    corp_hashes: dict[str, str] = {}
    for asset_id, entries in corp_by_asset.items():
        hashes: dict[str, str] = {}
        for session_date, digest in sorted(entries):
            hashes[f"corporate_actions:{session_date}"] = digest
        corp_hashes[asset_id] = canonical_json_text(hashes)
    return lookup, corp_hashes


def write_asset_manifest_rows(
    store: CanonicalStore,
    config: LoadedConfig,
    asset_id: str,
    session_dates: Sequence[str],
    *,
    feature_version: str = FEATURE_VERSION,
) -> list[dict[str, Any]]:
    """Bulk-build snapshot manifests for one asset/session set with one file read/table."""

    max_age, synthetic, rights_scope = _config_defaults(config)
    if store.rights_scope_id:
        rights_scope = store.rights_scope_id
    interval_minutes = int(config.raw["data"]["interval_minutes"])  # type: ignore[index]
    bars_by_session = _group_table_by_session(
        store.read_arrow_table("underlying_bars", asset_id=asset_id)
    )
    quotes_by_session = _group_table_by_session(
        store.read_arrow_table("option_quotes", asset_id=asset_id)
    )
    greeks_by_session = _group_table_by_session(
        store.read_arrow_table("option_greeks", asset_id=asset_id)
    )
    oi_by_session = _group_table_by_session(
        store.read_arrow_table("open_interest", asset_id=asset_id)
    )
    actions = store.read_table("corporate_actions", asset_id=asset_id)
    lookup, corp_hashes = _hash_lookup(store)
    all_rows: list[dict[str, Any]] = []
    for session_date in session_dates:
        hashes_dict = {
            table: lookup[(table, asset_id, session_date)]
            for table in SNAPSHOT_TABLES
            if table != "corporate_actions"
            and (table, asset_id, session_date) in lookup
        }
        hashes = corp_hashes.get(asset_id, "{}")
        if hashes_dict:
            import json

            hashes = canonical_json_text({**json.loads(hashes), **hashes_dict})
        rows = _manifest_rows_core(
            asset_id=asset_id,
            session_date=session_date,
            feature_version=feature_version,
            max_age=max_age,
            synthetic=synthetic,
            rights_scope=rights_scope,
            interval_minutes=interval_minutes,
            bars=bars_by_session.get(session_date, []),
            quotes=quotes_by_session.get(session_date, []),
            greeks=greeks_by_session.get(session_date, []),
            oi_rows=oi_by_session.get(session_date, []),
            actions=actions,
            hashes=hashes,
        )
        all_rows.extend(rows)
    if all_rows:
        store.write_table("snapshot_manifest", all_rows)
    return all_rows


def asof_snapshot(
    store: CanonicalStore,
    config: LoadedConfig,
    asset_id: str,
    decision_ts: str | datetime,
    *,
    feature_version: str = FEATURE_VERSION,
) -> dict[str, Any]:
    """Strict as-of snapshot for one asset at one decision instant."""

    parsed_ts = parse_utc(decision_ts)
    session_date = local_session_date(parsed_ts).isoformat()
    if not store.rights_scope_id:
        raise ConfigError("canonical store has no rights_scope_id")
    max_age, synthetic, rights_scope = _config_defaults(config)
    if store.rights_scope_id:
        rights_scope = store.rights_scope_id
    interval_minutes = int(config.raw["data"]["interval_minutes"])  # type: ignore[index]
    grid = decision_times(session_date, interval_minutes=interval_minutes)
    if parsed_ts not in grid:
        raise ConfigError(f"decision_ts {parsed_ts.isoformat()} is not on the decision grid")
    bars = store.read_table("underlying_bars", asset_id=asset_id, session_date=session_date)
    quotes = store.read_table("option_quotes", asset_id=asset_id, session_date=session_date)
    greeks = store.read_table("option_greeks", asset_id=asset_id, session_date=session_date)
    oi_rows = store.read_table("open_interest", asset_id=asset_id, session_date=session_date)
    actions = store.read_table("corporate_actions", asset_id=asset_id)
    hashes = _partition_hash_map(store, asset_id=asset_id, session_date=session_date)
    return _compute_snapshot(
        asset_id=asset_id,
        decision_ts=parsed_ts,
        session_date=session_date,
        feature_version=feature_version,
        bar_rows=bars,
        quote_rows=quotes,
        greek_rows=greeks,
        oi_rows=oi_rows,
        action_rows=actions,
        max_quote_age_seconds=max_age,
        synthetic=synthetic,
        rights_scope_id=rights_scope,
        source_partition_hashes=hashes,
    )


def snapshot_manifest_row(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "snapshot_hash": str(snapshot["snapshot_hash"]),
        "asset_id": str(snapshot["asset_id"]),
        "decision_ts": snapshot["decision_ts"],
        "feature_version": str(snapshot["feature_version"]),
        "source_partition_hashes": str(snapshot["source_partition_hashes"]),
        "latest_available_ts": snapshot.get("latest_available_ts"),
        "coverage": float(snapshot["coverage"]),
        "stale_count": int(snapshot["stale_count"]),
        "validity": bool(snapshot["validity"]),
        "session_id": str(snapshot["session_date"]),
        "schema_version": str(SNAPSHOT_MANIFEST_SCHEMA.metadata[b"mjepa.schema_version"].decode()),
        "synthetic": bool(snapshot["synthetic"]),
        "rights_scope_id": str(snapshot["rights_scope_id"]),
    }


def write_session_snapshots(
    store: CanonicalStore,
    config: LoadedConfig,
    asset_id: str,
    session_date: str,
    *,
    feature_version: str = FEATURE_VERSION,
) -> list[dict[str, Any]]:
    snapshots = build_session_snapshots(
        store,
        config,
        asset_id,
        session_date,
        feature_version=feature_version,
    )
    manifest_rows = [snapshot_manifest_row(snapshot) for snapshot in snapshots]
    if manifest_rows:
        store.write_table("snapshot_manifest", manifest_rows)
    return snapshots


__all__ = [
    "SNAPSHOT_TABLES",
    "asof_snapshot",
    "build_session_manifest_rows",
    "build_session_snapshots",
    "evaluate_greeks_row",
    "evaluate_quote_row",
    "select_latest_asof",
    "select_latest_by_key",
    "snapshot_manifest_row",
    "write_asset_manifest_rows",
    "write_session_manifest_rows",
    "write_session_snapshots",
]
