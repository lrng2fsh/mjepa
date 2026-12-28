"""DuckDB SQL audit, coverage and snapshot-manifest reporting (doc 02)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import duckdb

from ..config import config_raw
from ..provenance import atomic_write_json
from ..types import LoadedConfig
from .asof import write_asset_manifest_rows
from .ingest import load_synthetic_raw_manifest
from .store import CanonicalStore


def _sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _create_view(con: duckdb.DuckDBPyConnection, store: CanonicalStore, table: str) -> bool:
    table_root = store.root / table
    if not table_root.exists():
        return False
    pattern = (table_root / "*" / "*" / "part-00000.parquet").as_posix()
    con.execute(
        f"CREATE OR REPLACE VIEW {table} AS "
        f"SELECT * FROM read_parquet('{_sql_path(Path(pattern))}', union_by_name=true)"
    )
    return True


def _fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cursor = con.execute(sql)
    columns = [description[0] for description in cursor.description or []]
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def _asset_coverage(
    con: duckdb.DuckDBPyConnection,
    available_views: set[str],
) -> dict[str, dict[str, Any]]:
    coverage: dict[str, dict[str, Any]] = {}
    table_metrics = {
        "underlying_bars": "count(*) AS rows, count(DISTINCT session_date) AS sessions",
        "option_quotes": (
            "count(*) AS rows, count(DISTINCT session_date) AS sessions, "
            "sum(CASE WHEN (quality_flags & 12) = 0 THEN 1 ELSE 0 END) AS valid_rows, "
            "sum(CASE WHEN (quality_flags & 12) <> 0 THEN 1 ELSE 0 END) AS stale_rows"
        ),
        "option_greeks": "count(*) AS rows, count(DISTINCT session_date) AS sessions",
        "open_interest": "count(*) AS rows, count(DISTINCT session_date) AS sessions",
    }
    for table, metrics in table_metrics.items():
        if table not in available_views:
            continue
        rows = _fetch_dicts(
            con,
            f"SELECT asset_id, {metrics} FROM {table} GROUP BY asset_id ORDER BY asset_id",
        )
        for row in rows:
            asset = str(row["asset_id"])
            entry = coverage.setdefault(asset, {"asset_id": asset})
            entry[table] = {
                "rows": int(row["rows"]),
                "sessions": int(row["sessions"]),
                **(
                    {
                        "valid_rows": int(row.get("valid_rows", 0)),
                        "stale_rows": int(row.get("stale_rows", 0)),
                    }
                    if table == "option_quotes"
                    else {}
                ),
            }
    return coverage


def _asset_day_coverage(
    con: duckdb.DuckDBPyConnection,
    available_views: set[str],
) -> list[dict[str, Any]]:
    if "underlying_bars" not in available_views:
        return []
    bars = _fetch_dicts(
        con,
        "SELECT asset_id, session_date, count(*) AS bars, "
        "min(event_ts) AS min_event_ts, max(event_ts) AS max_event_ts "
        "FROM underlying_bars GROUP BY asset_id, session_date "
        "ORDER BY asset_id, session_date",
    )
    quote_map: dict[tuple[str, str], dict[str, Any]] = {}
    if "option_quotes" in available_views:
        for row in _fetch_dicts(
            con,
            "SELECT asset_id, session_date, count(*) AS quote_rows, "
            "sum(CASE WHEN (quality_flags & 12) = 0 THEN 1 ELSE 0 END) AS valid_quote_rows, "
            "count(DISTINCT instrument_id) AS instruments "
            "FROM option_quotes GROUP BY asset_id, session_date",
        ):
            quote_map[(str(row["asset_id"]), str(row["session_date"]))] = row
    greek_map: dict[tuple[str, str], int] = {}
    if "option_greeks" in available_views:
        for row in _fetch_dicts(
            con,
            "SELECT asset_id, session_date, count(*) AS greek_rows "
            "FROM option_greeks GROUP BY asset_id, session_date",
        ):
            greek_map[(str(row["asset_id"]), str(row["session_date"]))] = int(
                row["greek_rows"]
            )
    oi_map: dict[tuple[str, str], int] = {}
    if "open_interest" in available_views:
        for row in _fetch_dicts(
            con,
            "SELECT asset_id, session_date, count(*) AS oi_rows "
            "FROM open_interest GROUP BY asset_id, session_date",
        ):
            oi_map[(str(row["asset_id"]), str(row["session_date"]))] = int(
                row["oi_rows"]
            )
    result: list[dict[str, Any]] = []
    for row in bars:
        key = (str(row["asset_id"]), str(row["session_date"]))
        quotes = quote_map.get(key, {})
        result.append(
            {
                "asset_id": key[0],
                "session_date": key[1],
                "bars": int(row["bars"]),
                "option_quotes": int(quotes.get("quote_rows", 0)),
                "valid_option_quotes": int(quotes.get("valid_quote_rows", 0)),
                "option_instruments": int(quotes.get("instruments", 0)),
                "option_greeks": greek_map.get(key, 0),
                "open_interest": oi_map.get(key, 0),
                "min_event_ts": row.get("min_event_ts"),
                "max_event_ts": row.get("max_event_ts"),
            }
        )
    return result


def _table_summary(
    con: duckdb.DuckDBPyConnection,
    available_views: set[str],
    store: CanonicalStore,
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for table in sorted(available_views):
        rows = _fetch_dicts(con, f"SELECT count(*) AS row_count FROM {table}")
        summary: dict[str, Any] = dict(rows[0]) if rows else {"row_count": 0}
        for alias, expression in (
            ("revision_count", "count(DISTINCT source_revision)"),
            ("assets", "count(DISTINCT asset_id)"),
            ("min_event_ts", "min(event_ts)"),
            ("max_event_ts", "max(event_ts)"),
        ):
            try:
                extra = _fetch_dicts(con, f"SELECT {expression} AS {alias} FROM {table}")
            except duckdb.Error:
                continue
            if extra:
                summary[alias] = extra[0].get(alias)
        partitions = store.list_partitions(table=table)
        summary["partition_count"] = len(partitions)
        summaries[table] = {
            key: (value.isoformat() if isinstance(value, datetime) else value)
            for key, value in summary.items()
        }
    return summaries


def build_all_snapshot_manifests(
    store: CanonicalStore,
    config: LoadedConfig,
    *,
    assets: list[str] | None = None,
    session_dates: list[str] | None = None,
) -> int:
    if assets is None:
        table = store.read_arrow_table("underlying_bars")
        assets = sorted(
            {str(value) for value in table.column("asset_id").to_pylist() if value is not None}
        )
    if session_dates is None:
        table = store.read_arrow_table("underlying_bars")
        session_dates = sorted(
            {
                str(value)
                for value in table.column("session_date").to_pylist()
                if value is not None and str(value) != "_all"
            }
        )
    written = 0
    for asset_id in assets:
        rows = write_asset_manifest_rows(
            store, config, asset_id, session_dates
        )
        written += len(rows)
    return written


def run_audit(
    store: CanonicalStore,
    config: LoadedConfig,
    *,
    build_snapshots: bool = True,
    write_report: bool = True,
) -> dict[str, Any]:
    """Run DuckDB SQL audit and return expected-vs-valid/coverage report."""

    snapshots_built = 0
    if build_snapshots:
        snapshots_built = build_all_snapshot_manifests(store, config)
    con = duckdb.connect(":memory:")
    try:
        view_tables = [
            "instruments",
            "underlying_bars",
            "underlying_quotes",
            "option_quotes",
            "option_trades",
            "option_greeks",
            "open_interest",
            "corporate_actions",
            "event_calendar",
            "snapshot_manifest",
            "quarantine",
        ]
        available_views = {
            table
            for table in view_tables
            if _create_view(con, store, table)
        }
        table_summaries = _table_summary(con, available_views, store)
        coverage = _asset_coverage(con, available_views)
        coverage_by_day = _asset_day_coverage(con, available_views)
        quarantine_by_reason: dict[str, int] = {}
        quarantine_by_table: dict[str, int] = {}
        if "quarantine" in available_views:
            for row in _fetch_dicts(
                con,
                "SELECT source_table, reason, count(*) AS n FROM quarantine "
                "GROUP BY source_table, reason ORDER BY source_table, reason",
            ):
                key = f"{row['source_table']}:{row['reason']}"
                quarantine_by_reason[key] = int(row["n"])
            for row in _fetch_dicts(
                con,
                "SELECT source_table, count(*) AS n FROM quarantine GROUP BY source_table",
            ):
                quarantine_by_table[str(row["source_table"])] = int(row["n"])
        snapshot_summary: dict[str, Any] = {"row_count": 0}
        if "snapshot_manifest" in available_views:
            rows = _fetch_dicts(
                con,
                "SELECT count(*) AS row_count, "
                "count(DISTINCT asset_id) AS assets, "
                "count(DISTINCT session_id) AS sessions, "
                "avg(CASE WHEN validity THEN 1.0 ELSE 0.0 END) AS validity_fraction, "
                "min(coverage) AS min_coverage, "
                "avg(coverage) AS mean_coverage, "
                "max(coverage) AS max_coverage, "
                "sum(stale_count) AS stale_total "
                "FROM snapshot_manifest",
            )
            if rows:
                snapshot_summary = dict(rows[0])
        partition_checks = store.verify_partitions()
        failed_partitions = [item for item in partition_checks if not item.get("ok")]
    finally:
        con.close()

    raw: Mapping[str, Any] = config_raw(config)
    data = raw["data"]
    assert isinstance(data, Mapping)
    raw_manifest: dict[str, Any] | None
    try:
        raw_manifest = load_synthetic_raw_manifest(config)
    except Exception:
        raw_manifest = None
    expected_raw_counts = (
        raw_manifest.get("row_counts", {}) if isinstance(raw_manifest, dict) else {}
    )
    canonical_counts = {
        table: int(summary.get("row_count", 0))
        for table, summary in table_summaries.items()
    }
    expected_vs_valid = {
        "raw_manifest_row_counts": expected_raw_counts,
        "canonical_row_counts": canonical_counts,
        "underlying_bars": {
            "expected_raw": expected_raw_counts.get("underlying_bars.jsonl"),
            "canonical": canonical_counts.get("underlying_bars", 0),
        },
        "option_quotes": {
            "expected_raw": expected_raw_counts.get("option_quotes.jsonl"),
            "canonical": canonical_counts.get("option_quotes", 0),
            "quarantined": quarantine_by_table.get("option_quotes", 0),
        },
        "option_greeks": {
            "canonical": canonical_counts.get("option_greeks", 0),
            "quarantined": quarantine_by_table.get("option_greeks", 0),
        },
        "open_interest": {
            "canonical": canonical_counts.get("open_interest", 0),
            "quarantined": quarantine_by_table.get("open_interest", 0),
        },
        "corporate_actions": {
            "expected_raw": expected_raw_counts.get("events.jsonl"),
            "canonical": canonical_counts.get("corporate_actions", 0),
        },
    }
    latency_assumptions = {
        "max_quote_age_seconds": int(data["max_quote_age_seconds"]),
        "interval_minutes": int(data["interval_minutes"]),
        "event_ts_definition": "bar close or quote timestamp in UTC",
        "available_ts_definition": "conservative observation/publication instant; "
        "must be <= decision_ts",
        "open_interest_availability": "prior-session report available at session open; "
        "never same-day final intraday OI",
        "stale_or_age_unknown_quality_bits": {"stale": 4, "age_unknown": 8},
        "decision_grid": "regular-session 5-minute bar closes 09:35..16:00 ET "
        "(early close handled by XNYS calendar)",
    }
    report: dict[str, Any] = {
        "status": "ok" if not failed_partitions else "warning",
        "provider": store.provider,
        "synthetic": store.synthetic,
        "rights_scope_id": store.rights_scope_id,
        "duckdb_version": duckdb.__version__,
        "tables": table_summaries,
        "coverage_by_asset": coverage,
        "coverage_by_asset_day": coverage_by_day,
        "quarantine": {
            "total_rows": int(canonical_counts.get("quarantine", 0)),
            "by_reason": quarantine_by_reason,
            "by_source_table": quarantine_by_table,
        },
        "snapshot_manifests": {
            **{
                key: (
                    value.isoformat() if isinstance(value, datetime) else value
                )
                for key, value in snapshot_summary.items()
            },
            "built_this_audit": snapshots_built,
        },
        "expected_vs_valid": expected_vs_valid,
        "latency_assumptions": latency_assumptions,
        "partition_integrity": {
            "checked": len(partition_checks),
            "failed": len(failed_partitions),
            "all_ok": len(failed_partitions) == 0,
            "failures": failed_partitions[:10],
        },
        "validity": {
            "canonical_partitions_ok": len(failed_partitions) == 0,
            "scope_enforced": store.rights_scope_id == "synthetic-local",
            "synthetic_only": store.synthetic,
        },
    }
    report = cast(dict[str, Any], _json_safe(report))
    report_path: Path | None = None
    if write_report:
        report_path = config.artifact_dir / "audit" / "canonical_audit.json"
        report["report_path"] = str(report_path)
        atomic_write_json(report_path, report, canonical=False)
    return report


__all__ = ["build_all_snapshot_manifests", "run_audit"]
