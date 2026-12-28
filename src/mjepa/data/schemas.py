"""Deterministic canonical Arrow schemas and provenance helpers (doc 02)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import pyarrow as pa

SCHEMA_VERSION = "1.0.0"
CANONICAL_SCHEMA_VERSION = "1.0"
FEATURE_VERSION = "canonical-v1"
TS_TYPE = pa.timestamp("us", tz="UTC")
QUALITY_MISSING_QUOTE = 1
QUALITY_CROSSED_QUOTE = 2
QUALITY_STALE_QUOTE = 4
QUALITY_AGE_UNKNOWN = 8


@lru_cache(maxsize=65536)
def _parse_utc_text(text: str) -> datetime:
    normalized = text.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"invalid timestamp: {text!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def parse_utc(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp/date into timezone-aware UTC datetime."""

    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    return _parse_utc_text(str(value))


def format_utc(value: datetime) -> str:
    dt = value.astimezone(UTC)
    return (
        f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T"
        f"{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}."
        f"{dt.microsecond:06d}Z"
    )


def _complex_hashable(value: Any) -> Any:
    if isinstance(value, datetime):
        return ("__datetime__", format_utc(value))
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _complex_hashable(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_complex_hashable(item) for item in value)
    return value


def record_hash_for(row: Mapping[str, Any]) -> str:
    """Fast deterministic SHA-256 over row content excluding record_hash itself."""

    parts: list[tuple[str, Any]] = []
    for key in sorted(row):
        if key == "record_hash":
            continue
        value = row[key]
        if isinstance(value, datetime):
            value = ("__datetime__", format_utc(value))
        elif isinstance(value, float):
            value = ("__float__", repr(value))
        elif isinstance(value, (Mapping, list, tuple)):
            value = _complex_hashable(value)
        parts.append((str(key), value))
    return hashlib.sha256(repr(tuple(parts)).encode("utf-8")).hexdigest()


def with_record_hash(
    row: dict[str, Any], *, forced_hash: str | None = None
) -> dict[str, Any]:
    result = dict(row)
    result["record_hash"] = forced_hash or record_hash_for(result)
    return result


def _common_fields() -> list[pa.Field]:
    return [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("source_revision", pa.string(), nullable=False),
        pa.field("event_ts", TS_TYPE, nullable=False),
        pa.field("available_ts", TS_TYPE, nullable=False),
        pa.field("ingest_ts", TS_TYPE, nullable=False),
        pa.field("ingest_batch_id", pa.string(), nullable=False),
        pa.field("quality_flags", pa.uint32(), nullable=False),
        pa.field("record_hash", pa.string(), nullable=False),
    ]


def _schema(table: str, specific: list[pa.Field]) -> pa.Schema:
    return pa.schema(
        _common_fields() + specific,
        metadata={
            b"mjepa.schema_version": CANONICAL_SCHEMA_VERSION.encode(),
            b"mjepa.spec_version": SCHEMA_VERSION.encode(),
            b"mjepa.table": table.encode(),
        },
    )


INSTRUMENTS_SCHEMA = _schema(
    "instruments",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("root", pa.string(), nullable=False),
        pa.field("asset_class", pa.string(), nullable=False),
        pa.field("currency", pa.string(), nullable=False),
        pa.field("exchange", pa.string(), nullable=False),
        pa.field("effective_from", TS_TYPE, nullable=False),
        pa.field("effective_to", TS_TYPE, nullable=True),
        pa.field("listing_ts", TS_TYPE, nullable=True),
        pa.field("last_trade_ts", TS_TYPE, nullable=True),
        pa.field("expiry_ts", TS_TYPE, nullable=True),
        pa.field("settlement_ts", TS_TYPE, nullable=True),
        pa.field("right", pa.string(), nullable=True),
        pa.field("strike_mills", pa.int64(), nullable=True),
        pa.field("multiplier", pa.int32(), nullable=False),
        pa.field("exercise_style", pa.string(), nullable=True),
        pa.field("settlement_type", pa.string(), nullable=True),
        pa.field("deliverable_version", pa.string(), nullable=False),
        pa.field("standard_only", pa.bool_(), nullable=False),
    ],
)

UNDERLYING_BARS_SCHEMA = _schema(
    "underlying_bars",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("bar_start_ts", TS_TYPE, nullable=False),
        pa.field("open", pa.float64(), nullable=False),
        pa.field("high", pa.float64(), nullable=False),
        pa.field("low", pa.float64(), nullable=False),
        pa.field("close", pa.float64(), nullable=False),
        pa.field("volume", pa.int64(), nullable=False),
        pa.field("adjusted_flag", pa.bool_(), nullable=False),
        pa.field("interval_seconds", pa.int32(), nullable=False),
        pa.field("known_split_factor", pa.float64(), nullable=True),
        pa.field("known_dividend_reference", pa.string(), nullable=True),
    ],
)

UNDERLYING_QUOTES_SCHEMA = _schema(
    "underlying_quotes",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("sequence", pa.int64(), nullable=False),
        pa.field("bid", pa.float64(), nullable=False),
        pa.field("ask", pa.float64(), nullable=False),
        pa.field("bid_size", pa.int64(), nullable=True),
        pa.field("ask_size", pa.int64(), nullable=True),
        pa.field("quote_event_ts", TS_TYPE, nullable=True),
    ],
)

OPTION_QUOTES_SCHEMA = _schema(
    "option_quotes",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("sequence", pa.int64(), nullable=False),
        pa.field("bid", pa.float64(), nullable=False),
        pa.field("ask", pa.float64(), nullable=False),
        pa.field("bid_size", pa.int64(), nullable=True),
        pa.field("ask_size", pa.int64(), nullable=True),
        pa.field("quote_event_ts", TS_TYPE, nullable=True),
        pa.field("quote_condition", pa.int32(), nullable=False),
        pa.field("sampling_interval", pa.int32(), nullable=False),
        pa.field("option_volume", pa.int64(), nullable=True),
    ],
)

OPTION_TRADES_SCHEMA = _schema(
    "option_trades",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("sequence", pa.int64(), nullable=False),
        pa.field("trade_price", pa.float64(), nullable=False),
        pa.field("size", pa.int64(), nullable=False),
        pa.field("condition", pa.int32(), nullable=True),
        pa.field("trade_sign", pa.string(), nullable=True),
    ],
)

OPTION_GREEKS_SCHEMA = _schema(
    "option_greeks",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("IV", pa.float64(), nullable=False),
        pa.field("delta", pa.float64(), nullable=False),
        pa.field("gamma", pa.float64(), nullable=False),
        pa.field("theta", pa.float64(), nullable=False),
        pa.field("vega", pa.float64(), nullable=False),
        pa.field("rho", pa.float64(), nullable=False),
        pa.field("underlying_spot", pa.float64(), nullable=False),
        pa.field("rate", pa.float64(), nullable=False),
        pa.field("div_yield", pa.float64(), nullable=False),
        pa.field("TTE_years", pa.float64(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("units_id", pa.string(), nullable=False),
        pa.field("price_source", pa.string(), nullable=False),
        pa.field("invalid_reason", pa.string(), nullable=True),
    ],
)

OPEN_INTEREST_SCHEMA = _schema(
    "open_interest",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("report_ts", TS_TYPE, nullable=False),
        pa.field("as_of_session", pa.string(), nullable=False),
        pa.field("open_interest", pa.int64(), nullable=False),
        pa.field("availability_provenance", pa.string(), nullable=False),
    ],
)

CORPORATE_ACTIONS_SCHEMA = _schema(
    "corporate_actions",
    [
        pa.field("instrument_id", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("announced_ts", TS_TYPE, nullable=True),
        pa.field("effective_ts", TS_TYPE, nullable=False),
        pa.field("split_factor", pa.float64(), nullable=True),
        pa.field("dividend_amount", pa.float64(), nullable=True),
        pa.field("currency", pa.string(), nullable=False),
    ],
)

EVENT_CALENDAR_SCHEMA = _schema(
    "event_calendar",
    [
        pa.field("asset_id", pa.string(), nullable=True),
        pa.field("event_id", pa.string(), nullable=False),
        pa.field("scheduled_ts", TS_TYPE, nullable=False),
        pa.field("published_ts", TS_TYPE, nullable=True),
        pa.field("event_kind", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
    ],
)

SNAPSHOT_MANIFEST_SCHEMA = pa.schema(
    [
        pa.field("snapshot_hash", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("decision_ts", TS_TYPE, nullable=False),
        pa.field("feature_version", pa.string(), nullable=False),
        pa.field("source_partition_hashes", pa.string(), nullable=False),
        pa.field("latest_available_ts", TS_TYPE, nullable=True),
        pa.field("coverage", pa.float64(), nullable=False),
        pa.field("stale_count", pa.int32(), nullable=False),
        pa.field("validity", pa.bool_(), nullable=False),
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("synthetic", pa.bool_(), nullable=False),
        pa.field("rights_scope_id", pa.string(), nullable=False),
    ],
    metadata={
        b"mjepa.schema_version": CANONICAL_SCHEMA_VERSION.encode(),
        b"mjepa.spec_version": SCHEMA_VERSION.encode(),
        b"mjepa.table": b"snapshot_manifest",
    },
)

QUARANTINE_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("source_table", pa.string(), nullable=False),
        pa.field("reason", pa.string(), nullable=False),
        pa.field("record_hash", pa.string(), nullable=False),
        pa.field("source_revision", pa.string(), nullable=True),
        pa.field("event_ts", TS_TYPE, nullable=True),
        pa.field("payload_json", pa.string(), nullable=False),
    ],
    metadata={
        b"mjepa.schema_version": CANONICAL_SCHEMA_VERSION.encode(),
        b"mjepa.spec_version": SCHEMA_VERSION.encode(),
        b"mjepa.table": b"quarantine",
    },
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "instruments": INSTRUMENTS_SCHEMA,
    "underlying_bars": UNDERLYING_BARS_SCHEMA,
    "underlying_quotes": UNDERLYING_QUOTES_SCHEMA,
    "option_quotes": OPTION_QUOTES_SCHEMA,
    "option_trades": OPTION_TRADES_SCHEMA,
    "option_greeks": OPTION_GREEKS_SCHEMA,
    "open_interest": OPEN_INTEREST_SCHEMA,
    "corporate_actions": CORPORATE_ACTIONS_SCHEMA,
    "event_calendar": EVENT_CALENDAR_SCHEMA,
    "snapshot_manifest": SNAPSHOT_MANIFEST_SCHEMA,
    "quarantine": QUARANTINE_SCHEMA,
}

TABLE_PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "instruments": ("instrument_id", "effective_from"),
    "underlying_bars": ("instrument_id", "event_ts", "source_id", "source_revision"),
    "underlying_quotes": (
        "instrument_id",
        "event_ts",
        "sequence",
        "source_id",
        "source_revision",
    ),
    "option_quotes": ("instrument_id", "event_ts", "sequence", "source_id", "source_revision"),
    "option_trades": ("instrument_id", "event_ts", "sequence", "source_id", "source_revision"),
    "option_greeks": ("instrument_id", "event_ts", "source_id", "source_revision"),
    "open_interest": ("instrument_id", "report_ts", "source_id", "source_revision"),
    "corporate_actions": ("instrument_id", "effective_ts", "source_id", "source_revision"),
    "event_calendar": ("event_id", "scheduled_ts", "source_id", "source_revision"),
    "snapshot_manifest": ("asset_id", "decision_ts", "feature_version"),
    "quarantine": ("source_table", "reason", "record_hash"),
}

MARKET_TABLES: tuple[str, ...] = (
    "underlying_bars",
    "underlying_quotes",
    "option_quotes",
    "option_trades",
    "option_greeks",
    "open_interest",
    "corporate_actions",
    "event_calendar",
)


def schema_for(table: str) -> pa.Schema:
    if table not in TABLE_SCHEMAS:
        raise KeyError(f"unknown canonical table: {table}")
    return TABLE_SCHEMAS[table]


def primary_key_for(table: str) -> tuple[str, ...]:
    return TABLE_PRIMARY_KEYS[table]
