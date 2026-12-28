"""Raw synthetic adapter and canonical ingestion into immutable partitions."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ..config import config_raw, parse_json_strict
from ..exceptions import BudgetError, ConfigError, RightsError
from ..provenance import sha256_bytes, sha256_file
from ..types import (
    OPERATOR_RIGHTS_SCOPE,
    SYNTHETIC_RIGHTS_SCOPE,
    SYNTHETIC_SCHEMA_VERSION,
    SYNTHETIC_SOURCE_ID,
    LoadedConfig,
)
from .schemas import (
    QUALITY_AGE_UNKNOWN,
    QUALITY_CROSSED_QUOTE,
    QUALITY_MISSING_QUOTE,
    QUALITY_STALE_QUOTE,
    parse_utc,
    with_record_hash,
)
from .store import CanonicalStore, deduplicate_table_rows, make_quarantine_row

SYNTHETIC_FILES = (
    "underlying_bars.jsonl",
    "option_quotes.jsonl",
    "leakage_sentinel.jsonl",
    "events.jsonl",
)
NY_ZONE = ZoneInfo("America/New_York")


def canonical_store_for_config(
    config: LoadedConfig,
    *,
    provider: str = "synthetic",
    synthetic: bool | None = None,
    rights_scope_id: str | None = None,
    lineage: dict[str, Any] | None = None,
) -> CanonicalStore:
    raw = config_raw(config)
    data = raw.get("data")
    if not isinstance(data, dict):
        raise ConfigError("config.data is missing")
    is_synthetic = provider == "synthetic" if synthetic is None else synthetic
    scope = rights_scope_id or (
        SYNTHETIC_RIGHTS_SCOPE if is_synthetic else OPERATOR_RIGHTS_SCOPE
    )
    return CanonicalStore.for_provider(
        config.data_dir / "canonical",
        provider=provider,
        synthetic=is_synthetic,
        rights_scope_id=scope,
        lineage=lineage or {},
    )


def canonical_store_for_mode(config: LoadedConfig, *, synthetic: bool) -> CanonicalStore:
    """Resolve the canonical store for the synthetic or configured provider mode."""

    provider = "synthetic" if synthetic else str(_data_section(config).get("provider", "synthetic"))
    is_synthetic = provider == "synthetic"
    return canonical_store_for_config(
        config,
        provider=provider,
        synthetic=is_synthetic,
        rights_scope_id=SYNTHETIC_RIGHTS_SCOPE if is_synthetic else OPERATOR_RIGHTS_SCOPE,
    )


def _data_section(config: LoadedConfig) -> dict[str, Any]:
    raw = config_raw(config)
    data = raw.get("data")
    if not isinstance(data, dict):
        raise ConfigError("config.data is missing")
    return data


def _raw_manifest_path(config: LoadedConfig) -> Path:
    return config.data_dir / "synthetic" / "manifest.json"


def load_synthetic_raw_manifest(config: LoadedConfig) -> dict[str, Any]:
    manifest_path = _raw_manifest_path(config)
    if not manifest_path.is_file():
        raise ConfigError(
            f"synthetic raw manifest not found: {manifest_path}; "
            "run `synthetic generate` first"
        )
    try:
        manifest = parse_json_strict(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read synthetic raw manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ConfigError("synthetic raw manifest must be a JSON object")
    if manifest.get("synthetic") is not True:
        raise ConfigError("synthetic raw manifest must be marked synthetic=true")
    if manifest.get("rights_scope_id") != SYNTHETIC_RIGHTS_SCOPE:
        raise ConfigError("synthetic raw manifest has unexpected rights_scope_id")
    if not isinstance(manifest.get("files"), dict):
        raise ConfigError("synthetic raw manifest is missing files metadata")
    return manifest


def _managed_existing_bytes(config: LoadedConfig) -> int:
    total = 0
    for root in (config.data_dir, config.artifact_dir):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    continue
    return total


def plan_ingest(config: LoadedConfig, *, provider: str = "synthetic") -> dict[str, Any]:
    """Dry-run plan with raw lineage, expected rows and conservative disk estimate."""

    if provider != "synthetic":
        raise ConfigError(
            f"provider {provider!r} canonical ingestion mapping is not implemented; "
            "use `research real-pilot` for exploratory local real-data study"
        )
    manifest = load_synthetic_raw_manifest(config)
    synthetic_dir = _raw_manifest_path(config).parent
    raw_file_bytes = 0
    file_status: dict[str, Any] = {}
    for name in SYNTHETIC_FILES:
        path = synthetic_dir / name
        entry = manifest["files"].get(name) if isinstance(manifest.get("files"), dict) else None
        if path.is_file():
            raw_file_bytes += path.stat().st_size
            actual_hash = sha256_file(path)
            expected_hash = entry.get("sha256") if isinstance(entry, dict) else None
            file_status[name] = {
                "exists": True,
                "bytes": path.stat().st_size,
                "sha256": actual_hash,
                "manifest_sha256": expected_hash,
                "hash_matches_manifest": expected_hash == actual_hash,
            }
        else:
            file_status[name] = {"exists": False, "bytes": 0, "manifest_sha256": None}
    raw = config_raw(config)
    limits = raw["limits"]
    assert isinstance(limits, dict)
    cap_bytes = int(float(limits["max_disk_gb_decimal"]) * 1_000_000_000)
    existing = _managed_existing_bytes(config)
    estimated_output_bytes = raw_file_bytes
    within_quota = existing + estimated_output_bytes <= cap_bytes
    return {
        "provider": provider,
        "synthetic": True,
        "dry_run": True,
        "raw_manifest_path": str(_raw_manifest_path(config)),
        "raw_manifest_sha256": sha256_file(_raw_manifest_path(config)),
        "raw_manifest_content_sha256": manifest.get("content_sha256"),
        "raw_row_counts": manifest.get("row_counts", {}),
        "raw_files": file_status,
        "raw_total_bytes": raw_file_bytes,
        "estimated_output_bytes": estimated_output_bytes,
        "existing_managed_bytes": existing,
        "disk_cap_bytes": cap_bytes,
        "within_quota": within_quota,
        "lineage_assumptions": {
            "event_ts_monotonic_within_partition": True,
            "available_ts_gte_event_ts": True,
            "ingest_ts_gte_available_ts": True,
            "synthetic_only": True,
            "no_licensed_records": True,
        },
    }


def ensure_ingest_quota(config: LoadedConfig, plan: dict[str, Any]) -> None:
    if not bool(plan.get("within_quota")):
        raise BudgetError(
            "estimated canonical ingestion bytes exceed max_disk_gb_decimal quota"
        )


def _quality_bitmask(raw_flags: Any, *, source_table: str) -> int:
    if raw_flags is None:
        return 0
    if isinstance(raw_flags, int) and not isinstance(raw_flags, bool):
        if raw_flags < 0:
            raise ValueError("negative_quality_flags")
        return raw_flags
    if not isinstance(raw_flags, list):
        raise ValueError("invalid_quality_flags")
    bits = 0
    mapping = {
        "missing_quote": QUALITY_MISSING_QUOTE,
        "crossed_quote": QUALITY_CROSSED_QUOTE,
        "stale_quote": QUALITY_STALE_QUOTE,
        "age_unknown": QUALITY_AGE_UNKNOWN,
    }
    for flag in raw_flags:
        if flag in mapping:
            bits |= mapping[flag]
    del source_table
    return bits


def _raw_common(raw: dict[str, Any], *, quality_flags: int) -> dict[str, Any]:
    for field in (
        "source_id",
        "schema_version",
        "source_revision",
        "ingest_batch_id",
    ):
        value = raw.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"missing_{field}")
    event_ts = parse_utc(raw["event_ts"])
    available_ts = parse_utc(raw["available_ts"])
    ingest_ts = parse_utc(raw["ingest_ts"])
    if available_ts < event_ts:
        raise ValueError("availability_before_event")
    if ingest_ts < available_ts:
        raise ValueError("ingest_before_availability")
    return {
        "source_id": str(raw["source_id"]),
        "schema_version": str(raw["schema_version"]),
        "source_revision": str(raw["source_revision"]),
        "event_ts": event_ts,
        "available_ts": available_ts,
        "ingest_ts": ingest_ts,
        "ingest_batch_id": str(raw["ingest_batch_id"]),
        "quality_flags": quality_flags,
    }


def _parse_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid_{name}")
    return value


def _parse_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid_{name}")
    return value


def _parse_finite(value: Any, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid_{name}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"nonfinite_{name}")
    if number < 0 or (not allow_zero and number == 0):
        raise ValueError(f"invalid_{name}")
    return number


def _parse_signed_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid_{name}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"nonfinite_{name}")
    return number


def _canonicalize_bar(
    raw: dict[str, Any],
    *,
    config: LoadedConfig,
    allowed_assets: set[str],
    record_hash: str | None = None,
) -> dict[str, Any]:
    asset_id = raw.get("asset_id")
    if not isinstance(asset_id, str) or asset_id not in allowed_assets:
        raise ValueError("unknown_instrument")
    if raw.get("synthetic") is not True:
        raise ValueError("not_synthetic")
    common = _raw_common(
        raw,
        quality_flags=_quality_bitmask(
            raw.get("quality_flags", 0), source_table="underlying_bars"
        ),
    )
    bar_start = parse_utc(raw["bar_start_ts"])
    interval_minutes = int(_data_section(config)["interval_minutes"])
    if parse_utc(raw["bar_end_ts"]) != common["event_ts"]:
        raise ValueError("bar_end_event_mismatch")
    open_price = _parse_finite(raw.get("open"), "open", allow_zero=False)
    high = _parse_finite(raw.get("high"), "high", allow_zero=False)
    low = _parse_finite(raw.get("low"), "low", allow_zero=False)
    close = _parse_finite(raw.get("close"), "close", allow_zero=False)
    if high < low or not (low <= open_price <= high) or not (low <= close <= high):
        raise ValueError("invalid_ohlc")
    volume = _parse_nonneg_int(raw.get("volume"), "volume")
    session_date = raw.get("session_date")
    if not isinstance(session_date, str):
        raise ValueError("missing_session_date")
    row = {
        **common,
        "instrument_id": asset_id,
        "asset_id": asset_id,
        "session_date": session_date,
        "bar_start_ts": bar_start,
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "adjusted_flag": False,
        "interval_seconds": interval_minutes * 60,
        "known_split_factor": None,
        "known_dividend_reference": None,
    }
    return with_record_hash(row, forced_hash=record_hash)


def _instrument_row(
    *,
    common: dict[str, Any],
    instrument_id: str,
    asset_id: str,
    symbol: str,
    root: str,
    asset_class: str,
    currency: str,
    exchange: str,
    effective_from: datetime,
    effective_to: datetime | None,
    listing_ts: datetime | None,
    last_trade_ts: datetime | None,
    expiry_ts: datetime | None,
    settlement_ts: datetime | None,
    right: str | None,
    strike_mills: int | None,
    multiplier: int,
    exercise_style: str | None,
    settlement_type: str | None,
    deliverable_version: str,
) -> dict[str, Any]:
    row = {
        **common,
        "event_ts": effective_from,
        "available_ts": effective_from,
        "ingest_ts": effective_from,
        "quality_flags": 0,
        "instrument_id": instrument_id,
        "asset_id": asset_id,
        "symbol": symbol,
        "root": root,
        "asset_class": asset_class,
        "currency": currency,
        "exchange": exchange,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "listing_ts": listing_ts,
        "last_trade_ts": last_trade_ts,
        "expiry_ts": expiry_ts,
        "settlement_ts": settlement_ts,
        "right": right,
        "strike_mills": strike_mills,
        "multiplier": multiplier,
        "exercise_style": exercise_style,
        "settlement_type": settlement_type,
        "deliverable_version": deliverable_version,
        "standard_only": True,
    }
    return with_record_hash(row)


def _expiry_datetime(expiry: str) -> datetime:
    try:
        day = date.fromisoformat(expiry)
    except ValueError as exc:
        raise ValueError("invalid_expiry") from exc
    return datetime.combine(day, time(16, 0), tzinfo=NY_ZONE).astimezone(UTC)


def _validate_option_instrument(
    raw: dict[str, Any],
    *,
    config: LoadedConfig,
    allowed_assets: set[str],
) -> dict[str, Any]:
    asset_id = raw.get("asset_id")
    instrument_id = raw.get("instrument_id")
    if (
        not isinstance(asset_id, str)
        or asset_id not in allowed_assets
        or not isinstance(instrument_id, str)
        or not instrument_id
    ):
        raise ValueError("unknown_instrument")
    if raw.get("synthetic") is not True:
        raise ValueError("not_synthetic")
    right = raw.get("right")
    if right not in {"C", "P"}:
        raise ValueError("unknown_deliverable")
    expiry = raw.get("expiry")
    if not isinstance(expiry, str):
        raise ValueError("unknown_deliverable")
    expiry_ts = _expiry_datetime(expiry)
    strike_mills = raw.get("strike_mills")
    if isinstance(strike_mills, bool) or not isinstance(strike_mills, int) or strike_mills <= 0:
        raise ValueError("unknown_deliverable")
    multiplier = raw.get("multiplier")
    standard_multiplier = int(_data_section(config)["standard_multiplier"])
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, int)
        or multiplier != standard_multiplier
    ):
        raise ValueError("unknown_deliverable")
    if raw.get("exercise_style") not in {None, "european"}:
        raise ValueError("unknown_deliverable")
    if raw.get("settlement_type") not in {None, "cash"}:
        raise ValueError("unknown_deliverable")
    event_ts = parse_utc(raw["event_ts"])
    return {
        "asset_id": asset_id,
        "instrument_id": instrument_id,
        "right": right,
        "expiry": expiry,
        "expiry_ts": expiry_ts,
        "strike_mills": strike_mills,
        "multiplier": multiplier,
        "event_ts": event_ts,
        "currency": str(raw.get("currency", "USD")),
        "exchange": str(raw.get("exchange", "SYNTH")),
        "exercise_style": "european",
        "settlement_type": "cash",
        "deliverable_version": "synthetic-v1",
    }


def _option_quote_row(
    raw: dict[str, Any],
    *,
    config: LoadedConfig,
    allowed_assets: set[str],
    validated: dict[str, Any] | None = None,
    record_hash: str | None = None,
) -> dict[str, Any] | None:
    if validated is None:
        _validate_option_instrument(raw, config=config, allowed_assets=allowed_assets)
    flags_list = raw.get("quality_flags", [])
    bits = _quality_bitmask(flags_list, source_table="option_quotes")
    if "missing_quote" in flags_list or raw.get("bid") is None or raw.get("ask") is None:
        raise ValueError("missing_quote")
    if "crossed_quote" in flags_list:
        raise ValueError("crossed_quote")
    common = _raw_common(raw, quality_flags=bits)
    bid = _parse_finite(raw.get("bid"), "bid")
    ask = _parse_finite(raw.get("ask"), "ask", allow_zero=False)
    if ask < bid or bid < 0 or ask <= 0:
        raise ValueError("crossed_quote")
    quote_event_ts: datetime | None = None
    if raw.get("quote_ts") is not None:
        quote_event_ts = parse_utc(raw["quote_ts"])
        if quote_event_ts > common["event_ts"]:
            raise ValueError("future_quote_timestamp")
    bid_size = raw.get("bid_size")
    ask_size = raw.get("ask_size")
    if bid_size is not None:
        bid_size = _parse_nonneg_int(bid_size, "bid_size")
    if ask_size is not None:
        ask_size = _parse_nonneg_int(ask_size, "ask_size")
    option_volume = raw.get("option_volume")
    if option_volume is not None:
        option_volume = _parse_nonneg_int(option_volume, "option_volume")
    if (
        raw.get("valid_quote") is False
        and "stale_quote" not in flags_list
        and "age_unknown" not in flags_list
    ):
        raise ValueError("invalid_quote")
    row = {
        **common,
        "instrument_id": str(raw["instrument_id"]),
        "asset_id": str(raw["asset_id"]),
        "session_date": str(raw["session_date"]),
        "sequence": 0,
        "bid": bid,
        "ask": ask,
        "bid_size": bid_size,
        "ask_size": ask_size,
        "quote_event_ts": quote_event_ts,
        "quote_condition": 0,
        "sampling_interval": int(_data_section(config)["interval_minutes"]) * 60,
        "option_volume": option_volume,
    }
    return with_record_hash(row, forced_hash=record_hash)


def _option_greeks_row(
    raw: dict[str, Any],
    *,
    config: LoadedConfig,
    allowed_assets: set[str],
    validated: dict[str, Any] | None = None,
    record_hash: str | None = None,
) -> dict[str, Any] | None:
    if validated is None:
        _validate_option_instrument(raw, config=config, allowed_assets=allowed_assets)
    if raw.get("valid_greeks") is not True:
        return None
    flags_list = raw.get("quality_flags", [])
    common = _raw_common(
        raw,
        quality_flags=_quality_bitmask(flags_list, source_table="option_greeks"),
    )
    row = {
        **common,
        "instrument_id": str(raw["instrument_id"]),
        "asset_id": str(raw["asset_id"]),
        "session_date": str(raw["session_date"]),
        "IV": _parse_finite(raw.get("iv"), "iv"),
        "delta": _parse_signed_finite(raw.get("delta"), "delta"),
        "gamma": _parse_finite(raw.get("gamma"), "gamma"),
        "theta": _parse_signed_finite(raw.get("theta"), "theta"),
        "vega": _parse_finite(raw.get("vega"), "vega"),
        "rho": _parse_signed_finite(raw.get("rho"), "rho"),
        "underlying_spot": _parse_finite(raw.get("spot"), "spot", allow_zero=False),
        "rate": _parse_signed_finite(raw.get("rate"), "rate"),
        "div_yield": _parse_signed_finite(raw.get("dividend_yield"), "div_yield"),
        "TTE_years": _parse_finite(raw.get("tte_years"), "tte_years", allow_zero=False),
        "model_id": "synthetic-european-bs-v1",
        "units_id": "per_share_v1",
        "price_source": "synthetic_mid",
        "invalid_reason": None,
    }
    return with_record_hash(row, forced_hash=record_hash)


def _open_interest_row(
    raw: dict[str, Any],
    *,
    config: LoadedConfig,
    allowed_assets: set[str],
    validated: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if validated is None:
        _validate_option_instrument(raw, config=config, allowed_assets=allowed_assets)
    open_interest = raw.get("open_interest")
    if open_interest is None:
        return None
    if isinstance(open_interest, bool) or not isinstance(open_interest, int) or open_interest < 0:
        raise ValueError("invalid_open_interest")
    available_raw = raw.get("oi_available_ts")
    as_of_session = raw.get("oi_as_of_session")
    if not isinstance(available_raw, str) or not isinstance(as_of_session, str):
        raise ValueError("unknown_oi_availability")
    published = parse_utc(available_raw)
    raw_event_ts = parse_utc(raw["event_ts"])
    if published > raw_event_ts:
        raise ValueError("late_open_interest")
    common = _raw_common(raw, quality_flags=0)
    session_date = str(raw["session_date"])
    row = {
        **common,
        "event_ts": published,
        "available_ts": published,
        "ingest_ts": published,
        "instrument_id": str(raw["instrument_id"]),
        "asset_id": str(raw["asset_id"]),
        "session_date": session_date,
        "report_ts": published,
        "as_of_session": as_of_session,
        "open_interest": open_interest,
        "availability_provenance": "prior_session_report_available_at_session_open",
    }
    return with_record_hash(row)


def _corporate_action_row(
    raw: dict[str, Any],
    *,
    allowed_assets: set[str],
) -> dict[str, Any]:
    asset_id = raw.get("asset_id")
    if not isinstance(asset_id, str) or asset_id not in allowed_assets:
        raise ValueError("unknown_instrument")
    if raw.get("event_type") != "corporate_action":
        raise ValueError("unknown_event_type")
    if raw.get("action") != "split":
        raise ValueError("unsupported_corporate_action")
    split_factor = _parse_finite(raw.get("split_factor"), "split_factor", allow_zero=False)
    announced = raw.get("announced_ts")
    announced_ts = parse_utc(announced) if isinstance(announced, str) else None
    effective_ts = parse_utc(raw["effective_ts"])
    available_ts = announced_ts or effective_ts
    if available_ts > effective_ts:
        raise ValueError("availability_after_event")
    row = {
        "source_id": str(raw.get("source_id", SYNTHETIC_SOURCE_ID)),
        "schema_version": str(raw.get("schema_version", SYNTHETIC_SCHEMA_VERSION)),
        "source_revision": str(raw.get("source_revision", "synthetic-v1")),
        "event_ts": effective_ts,
        "available_ts": available_ts,
        "ingest_ts": available_ts,
        "ingest_batch_id": str(raw.get("ingest_batch_id", "synthetic-events")),
        "quality_flags": 0,
        "instrument_id": asset_id,
        "asset_id": asset_id,
        "announced_ts": announced_ts,
        "effective_ts": effective_ts,
        "split_factor": split_factor,
        "dividend_amount": None,
        "currency": "USD",
    }
    return with_record_hash(row)


def _quarantine(
    *,
    source_table: str,
    reason: str,
    payload: dict[str, Any],
    event_ts: datetime | None = None,
) -> dict[str, Any]:
    source_revision = payload.get("source_revision")
    return make_quarantine_row(
        source_id=str(payload.get("source_id", SYNTHETIC_SOURCE_ID)),
        source_table=source_table,
        reason=reason,
        payload=payload,
        source_revision=str(source_revision) if source_revision is not None else None,
        event_ts=event_ts,
    )


def _iter_jsonl(
    path: Path,
) -> Iterator[tuple[int, dict[str, Any] | None, str | None, str]]:
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read raw file {path}: {exc}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            raw_hash = sha256_bytes(text.encode("utf-8"))
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                yield line_number, None, "invalid_json", raw_hash
                continue
            if not isinstance(payload, dict):
                yield line_number, None, "invalid_row_type", raw_hash
                continue
            yield line_number, payload, None, raw_hash


def _flush_partition_buffers(
    store: CanonicalStore,
    buffers: dict[str, list[dict[str, Any]]],
    quarantine_rows: list[dict[str, Any]],
) -> None:
    for table, rows in buffers.items():
        if not rows:
            continue
        unique_rows, conflicts, _duplicates = deduplicate_table_rows(table, rows)
        quarantine_rows.extend(conflicts)
        if unique_rows:
            store.write_table(table, unique_rows)


def ingest_synthetic(
    config: LoadedConfig,
    *,
    store: CanonicalStore | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest the deterministic synthetic fixture into canonical Parquet partitions."""

    plan = plan_ingest(config, provider="synthetic")
    if dry_run:
        return plan
    ensure_ingest_quota(config, plan)
    raw = config_raw(config)
    limits = raw.get("limits")
    if not isinstance(limits, dict) or limits.get("allow_cloud") is not False:
        raise RightsError("cloud transfer is not permitted for canonical ingestion")
    manifest = load_synthetic_raw_manifest(config)
    synthetic_dir = _raw_manifest_path(config).parent
    allowed_assets = {str(asset) for asset in manifest.get("assets", [])}
    if not allowed_assets:
        raise ConfigError("synthetic raw manifest has no assets")
    raw_manifest_sha256 = sha256_file(_raw_manifest_path(config))
    lineage = {
        "raw_manifest_path": str(_raw_manifest_path(config)),
        "raw_manifest_sha256": raw_manifest_sha256,
        "raw_content_sha256": manifest.get("content_sha256"),
        "raw_files": {
            name: {
                "sha256": plan["raw_files"][name].get("sha256"),
                "sha256_matches_manifest": plan["raw_files"][name].get(
                    "hash_matches_manifest"
                ),
            }
            for name in SYNTHETIC_FILES
        },
        "config_sha256": config.sha256,
        "schema_version": SYNTHETIC_SCHEMA_VERSION,
        "latency_assumptions": {
            "max_quote_age_seconds": int(_data_section(config)["max_quote_age_seconds"]),
            "event_ts_is_bar_close_or_quote_time": True,
            "available_ts_is_conservative_observation_time": True,
            "oi_available_at_session_open": True,
        },
    }
    if store is None:
        store = canonical_store_for_config(
            config,
            provider="synthetic",
            synthetic=True,
            rights_scope_id=SYNTHETIC_RIGHTS_SCOPE,
            lineage=lineage,
        )
    else:
        store.lineage = lineage
    quarantine_rows: list[dict[str, Any]] = []
    instrument_specs: dict[str, dict[str, Any]] = {}
    underlying_specs: dict[str, dict[str, Any]] = {}

    # 1. Underlying bars (streamed by asset/session partition).
    bars_path = synthetic_dir / "underlying_bars.jsonl"
    if bars_path.is_file():
        current_key: tuple[str, str] | None = None
        buffer: list[dict[str, Any]] = []
        last_event: datetime | None = None

        def flush_bars() -> None:
            nonlocal buffer
            if not buffer:
                return
            if current_key is not None:
                unique, conflicts, _ = deduplicate_table_rows("underlying_bars", buffer)
                quarantine_rows.extend(conflicts)
                if unique:
                    store.write_table("underlying_bars", unique)
            buffer = []

        for line_no, payload, error, raw_hash in _iter_jsonl(bars_path):
            if error is not None or payload is None:
                quarantine_rows.append(
                    _quarantine(
                        source_table="underlying_bars",
                        reason=error or "invalid_row",
                        payload={"line": line_no, "line_hash": raw_hash},
                    )
                )
                continue
            asset_id = str(payload.get("asset_id", "_all"))
            session_date = str(payload.get("session_date", "_all"))
            key = (asset_id, session_date)
            if current_key is not None and key != current_key:
                flush_bars()
                last_event = None
            current_key = key
            try:
                row = _canonicalize_bar(
                    payload,
                    config=config,
                    allowed_assets=allowed_assets,
                    record_hash=raw_hash,
                )
            except (ValueError, KeyError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "missing_field"
                quarantine_rows.append(
                    _quarantine(
                        source_table="underlying_bars",
                        reason=reason,
                        payload=payload,
                    )
                )
                continue
            event_ts = row["event_ts"]
            if last_event is not None and event_ts < last_event:
                quarantine_rows.append(
                    _quarantine(
                        source_table="underlying_bars",
                        reason="out_of_order_timestamp",
                        payload=payload,
                        event_ts=event_ts,
                    )
                )
                continue
            last_event = event_ts
            buffer.append(row)
            underlying_specs.setdefault(
                asset_id,
                {
                    "common": {
                        "source_id": row["source_id"],
                        "schema_version": row["schema_version"],
                        "source_revision": row["source_revision"],
                        "ingest_batch_id": row["ingest_batch_id"],
                    },
                    "effective_from": parse_utc(payload["bar_start_ts"]),
                },
            )
            if parse_utc(payload["bar_start_ts"]) < underlying_specs[asset_id]["effective_from"]:
                underlying_specs[asset_id]["effective_from"] = parse_utc(payload["bar_start_ts"])
        flush_bars()

    # 2. Option quotes -> canonical quotes/greeks/OI/quarantine.
    options_path = synthetic_dir / "option_quotes.jsonl"
    if options_path.is_file():
        current_key = None
        buffers: dict[str, list[dict[str, Any]]] = {
            "option_quotes": [],
            "option_greeks": [],
            "open_interest": [],
        }
        last_event = None
        oi_cache: set[tuple[Any, ...]] = set()

        def flush_options() -> None:
            nonlocal buffers
            _flush_partition_buffers(store, buffers, quarantine_rows)
            buffers = {
                "option_quotes": [],
                "option_greeks": [],
                "open_interest": [],
            }

        for line_no, payload, error, raw_hash in _iter_jsonl(options_path):
            if error is not None or payload is None:
                quarantine_rows.append(
                    _quarantine(
                        source_table="option_quotes",
                        reason=error or "invalid_row",
                        payload={"line": line_no, "line_hash": raw_hash},
                    )
                )
                continue
            asset_id = str(payload.get("asset_id", "_all"))
            session_date = str(payload.get("session_date", "_all"))
            key = (asset_id, session_date)
            if current_key is not None and key != current_key:
                flush_options()
                last_event = None
            current_key = key
            try:
                instrument = _validate_option_instrument(
                    payload, config=config, allowed_assets=allowed_assets
                )
            except (ValueError, KeyError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "missing_field"
                quarantine_rows.append(
                    _quarantine(
                        source_table="option_quotes",
                        reason=reason,
                        payload=payload,
                    )
                )
                continue
            spec = instrument_specs.get(instrument["instrument_id"])
            event_ts = instrument["event_ts"]
            if spec is None:
                instrument_specs[instrument["instrument_id"]] = {
                    "instrument": instrument,
                    "common": {
                        "source_id": str(payload.get("source_id", SYNTHETIC_SOURCE_ID)),
                        "schema_version": str(
                            payload.get("schema_version", SYNTHETIC_SCHEMA_VERSION)
                        ),
                        "source_revision": str(
                            payload.get("source_revision", "synthetic-v1")
                        ),
                        "ingest_batch_id": str(
                            payload.get("ingest_batch_id", "synthetic-ingest")
                        ),
                    },
                    "effective_from": event_ts,
                }
            elif event_ts < spec["effective_from"]:
                spec["effective_from"] = event_ts
            if last_event is not None and event_ts < last_event:
                quarantine_rows.append(
                    _quarantine(
                        source_table="option_quotes",
                        reason="out_of_order_timestamp",
                        payload=payload,
                        event_ts=event_ts,
                    )
                )
                continue
            last_event = event_ts
            try:
                quote_row = _option_quote_row(
                    payload,
                    config=config,
                    allowed_assets=allowed_assets,
                    validated=instrument,
                    record_hash=raw_hash,
                )
                if quote_row is not None:
                    buffers["option_quotes"].append(quote_row)
            except (ValueError, KeyError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "missing_field"
                quarantine_rows.append(
                    _quarantine(
                        source_table="option_quotes",
                        reason=reason,
                        payload=payload,
                        event_ts=event_ts,
                    )
                )
            try:
                greeks_row = _option_greeks_row(
                    payload,
                    config=config,
                    allowed_assets=allowed_assets,
                    validated=instrument,
                    record_hash=raw_hash,
                )
                if greeks_row is not None:
                    buffers["option_greeks"].append(greeks_row)
            except (ValueError, KeyError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "missing_field"
                quarantine_rows.append(
                    _quarantine(
                        source_table="option_greeks",
                        reason=reason,
                        payload=payload,
                        event_ts=event_ts,
                    )
                )
            oi_key = (
                payload.get("asset_id"),
                payload.get("session_date"),
                payload.get("instrument_id"),
                payload.get("open_interest"),
                payload.get("oi_available_ts"),
                payload.get("oi_as_of_session"),
                payload.get("source_revision"),
            )
            if oi_key not in oi_cache:
                oi_cache.add(oi_key)
                try:
                    oi_row = _open_interest_row(
                        payload,
                        config=config,
                        allowed_assets=allowed_assets,
                        validated=instrument,
                    )
                    if oi_row is not None:
                        buffers["open_interest"].append(oi_row)
                except (ValueError, KeyError) as exc:
                    reason = str(exc) if isinstance(exc, ValueError) else "missing_field"
                    quarantine_rows.append(
                        _quarantine(
                            source_table="open_interest",
                            reason=reason,
                            payload=payload,
                            event_ts=event_ts,
                        )
                    )
        flush_options()

    # 3. Instruments (underlying + options).
    instrument_rows: list[dict[str, Any]] = []
    for asset_id, spec in sorted(underlying_specs.items()):
        common = {
            **spec["common"],
            "event_ts": spec["effective_from"],
            "available_ts": spec["effective_from"],
            "ingest_ts": spec["effective_from"],
            "quality_flags": 0,
            "record_hash": "",
        }
        instrument_rows.append(
            _instrument_row(
                common=common,
                instrument_id=asset_id,
                asset_id=asset_id,
                symbol=asset_id,
                root=asset_id,
                asset_class="equity",
                currency="USD",
                exchange="SYNTH",
                effective_from=spec["effective_from"],
                effective_to=None,
                listing_ts=spec["effective_from"],
                last_trade_ts=None,
                expiry_ts=None,
                settlement_ts=None,
                right=None,
                strike_mills=None,
                multiplier=1,
                exercise_style=None,
                settlement_type=None,
                deliverable_version="synthetic-v1",
            )
        )
    for instrument_id, spec in sorted(instrument_specs.items()):
        instrument = spec["instrument"]
        common = {
            **spec["common"],
            "event_ts": spec["effective_from"],
            "available_ts": spec["effective_from"],
            "ingest_ts": spec["effective_from"],
            "quality_flags": 0,
            "record_hash": "",
        }
        instrument_rows.append(
            _instrument_row(
                common=common,
                instrument_id=instrument_id,
                asset_id=instrument["asset_id"],
                symbol=instrument_id,
                root=instrument["asset_id"],
                asset_class="option",
                currency=instrument["currency"],
                exchange=instrument["exchange"],
                effective_from=spec["effective_from"],
                effective_to=instrument["expiry_ts"],
                listing_ts=spec["effective_from"],
                last_trade_ts=instrument["expiry_ts"],
                expiry_ts=instrument["expiry_ts"],
                settlement_ts=instrument["expiry_ts"],
                right=instrument["right"],
                strike_mills=instrument["strike_mills"],
                multiplier=instrument["multiplier"],
                exercise_style=instrument["exercise_style"],
                settlement_type=instrument["settlement_type"],
                deliverable_version=instrument["deliverable_version"],
            )
        )
    if instrument_rows:
        unique_instruments, conflicts, _ = deduplicate_table_rows(
            "instruments", instrument_rows
        )
        quarantine_rows.extend(conflicts)
        store.write_table("instruments", unique_instruments)

    # 4. Corporate actions/events.
    events_path = synthetic_dir / "events.jsonl"
    if events_path.is_file():
        action_rows: list[dict[str, Any]] = []
        for line_no, payload, error, raw_hash in _iter_jsonl(events_path):
            if error is not None or payload is None:
                quarantine_rows.append(
                    _quarantine(
                        source_table="corporate_actions",
                        reason=error or "invalid_row",
                        payload={"line": line_no, "line_hash": raw_hash},
                    )
                )
                continue
            try:
                action_rows.append(
                    _corporate_action_row(payload, allowed_assets=allowed_assets)
                )
            except (ValueError, KeyError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "missing_field"
                quarantine_rows.append(
                    _quarantine(
                        source_table="corporate_actions",
                        reason=reason,
                        payload=payload,
                    )
                )
        if action_rows:
            unique_actions, conflicts, _ = deduplicate_table_rows(
                "corporate_actions", action_rows
            )
            quarantine_rows.extend(conflicts)
            store.write_table("corporate_actions", unique_actions)

    # 5. Quarantine rows.
    if quarantine_rows:
        # Quarantine table may receive many repeated payloads; keep all distinct reasons.
        unique_quarantine, _conflicts, _ = deduplicate_table_rows(
            "quarantine", quarantine_rows
        )
        if unique_quarantine:
            store.write_table("quarantine", unique_quarantine)

    dataset_manifest = store.write_dataset_manifest(
        extra={
            "raw_manifest_sha256": raw_manifest_sha256,
            "raw_content_sha256": manifest.get("content_sha256"),
            "raw_row_counts": manifest.get("row_counts", {}),
            "ingest_plan": {
                "expected_raw_files": list(SYNTHETIC_FILES),
                "all_raw_hashes_match_manifest": all(
                    bool(plan["raw_files"][name].get("hash_matches_manifest"))
                    for name in SYNTHETIC_FILES
                ),
            },
        }
    )
    return {
        "status": "ingested",
        "provider": "synthetic",
        "synthetic": True,
        "rights_scope_id": store.rights_scope_id,
        "dry_run": False,
        "store_root": str(store.root),
        "dataset_manifest_path": str(store.dataset_manifest_path()),
        "dataset_manifest": dataset_manifest,
        "raw_row_counts": manifest.get("row_counts", {}),
        "canonical_row_counts": dataset_manifest.get("table_row_counts", {}),
        "quarantine_rows": len(quarantine_rows),
        "lineage": lineage,
    }


def write_canonical_rows(
    store: CanonicalStore,
    table: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Helper for tests/tools to dedup, quarantine conflicts and write rows."""

    unique_rows, conflicts, duplicates = deduplicate_table_rows(table, rows)
    if unique_rows:
        store.write_table(table, unique_rows)
    if conflicts:
        unique_q, _c, _d = deduplicate_table_rows("quarantine", conflicts)
        store.write_table("quarantine", unique_q)
    return {
        "table": table,
        "accepted": len(unique_rows),
        "duplicates": duplicates,
        "quarantined": len(conflicts),
    }


__all__ = [
    "SYNTHETIC_FILES",
    "canonical_store_for_config",
    "ensure_ingest_quota",
    "ingest_synthetic",
    "load_synthetic_raw_manifest",
    "plan_ingest",
    "write_canonical_rows",
]
