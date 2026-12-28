"""Immutable partitioned Parquet canonical store with hashes, manifests and dedup."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..exceptions import ArtifactError, ConfigError
from ..provenance import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    canonical_json_text,
    sha256_bytes,
)
from .calendar import local_session_date
from .schemas import (
    CANONICAL_SCHEMA_VERSION,
    TABLE_PRIMARY_KEYS,
    TABLE_SCHEMAS,
    format_utc,
    record_hash_for,
    schema_for,
)


@dataclass(frozen=True)
class PartitionWrite:
    table: str
    asset_id: str
    session_date: str
    path: Path
    manifest_path: Path
    sha256: str
    row_count: int
    changed: bool


def _sort_value(value: Any) -> tuple[str, str]:
    if value is None:
        return ("0", "")
    if isinstance(value, datetime):
        return ("1", format_utc(value))
    if isinstance(value, bool):
        return ("2", "1" if value else "0")
    if isinstance(value, (int, float)):
        return ("3", f"{float(value):024.9f}")
    return ("4", str(value))


def _partition_keys(row: Mapping[str, Any]) -> tuple[str, str]:
    asset_id = str(row.get("asset_id") or row.get("instrument_id") or "_all")
    session_date = row.get("session_date")
    if isinstance(session_date, str) and session_date:
        return asset_id, session_date
    session_id = row.get("session_id")
    if isinstance(session_id, str) and session_id:
        return asset_id, session_id
    event_ts = row.get("event_ts")
    if isinstance(event_ts, datetime):
        return asset_id, local_session_date(event_ts).isoformat()
    if isinstance(event_ts, str) and event_ts:
        try:
            return asset_id, local_session_date(
                datetime.fromisoformat(event_ts.replace("Z", "+00:00"))
            ).isoformat()
        except ValueError:
            pass
    return asset_id, "_all"


def _validated_row(table: str, row: Mapping[str, Any]) -> dict[str, Any]:
    schema = schema_for(table)
    expected = [field.name for field in schema]
    result = dict(row)
    if "record_hash" in expected:
        if not result.get("record_hash"):
            result["record_hash"] = record_hash_for(result)
        if not isinstance(result["record_hash"], str) or not result["record_hash"]:
            raise ConfigError(f"invalid record_hash for {table}")
    extra = set(result) - set(expected)
    missing = set(expected) - set(result)
    if extra or missing:
        raise ConfigError(
            f"row schema mismatch for {table}: missing={sorted(missing)} extra={sorted(extra)}"
        )
    return result


def deduplicate_table_rows(
    table: str,
    rows: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Deduplicate by primary key + revision; conflicting payloads go to quarantine list."""

    if table not in TABLE_SCHEMAS:
        raise ConfigError(f"unknown canonical table: {table}")
    schema_names = {field.name for field in schema_for(table)}
    has_record_hash = "record_hash" in schema_names
    key_fields = TABLE_PRIMARY_KEYS[table]
    accepted: dict[tuple[Any, ...], tuple[dict[str, Any], str]] = {}
    quarantined: list[dict[str, Any]] = []
    duplicate_count = 0
    for raw_row in rows:
        row = dict(raw_row)
        if has_record_hash:
            if not row.get("record_hash"):
                row["record_hash"] = record_hash_for(row)
            row_hash = str(row["record_hash"])
        else:
            row_hash = record_hash_for(row)
        key = tuple(_sort_value(row.get(field)) for field in key_fields)
        existing = accepted.get(key)
        if existing is None:
            accepted[key] = (row, row_hash)
            continue
        if existing[1] == row_hash:
            duplicate_count += 1
            continue
        quarantined.append(
            {
                "source_id": str(row.get("source_id", "unknown")),
                "schema_version": CANONICAL_SCHEMA_VERSION,
                "source_table": table,
                "reason": "duplicate_key_conflict",
                "record_hash": row_hash,
                "source_revision": row.get("source_revision"),
                "event_ts": (
                    row.get("event_ts") if isinstance(row.get("event_ts"), datetime) else None
                ),
                "payload_json": canonical_json_text(
                    {
                        key: (
                            format_utc(value) if isinstance(value, datetime) else value
                        )
                        for key, value in row.items()
                    }
                ),
            }
        )
    ordered = [
        row
        for _, (row, _) in sorted(
            accepted.items(),
            key=lambda item: (
                item[0],
                item[1][1] if has_record_hash else "",
            ),
        )
    ]
    return ordered, quarantined, duplicate_count


def make_quarantine_row(
    *,
    source_id: str,
    source_table: str,
    reason: str,
    payload: Mapping[str, Any],
    source_revision: str | None = None,
    event_ts: datetime | None = None,
) -> dict[str, Any]:
    serializable: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, datetime):
            serializable[str(key)] = format_utc(value)
        else:
            serializable[str(key)] = value
    payload_text = canonical_json_text(serializable)
    payload_hash = sha256_bytes(payload_text.encode("utf-8"))
    return {
        "source_id": source_id,
        "schema_version": CANONICAL_SCHEMA_VERSION,
        "source_table": source_table,
        "reason": reason,
        "record_hash": payload_hash,
        "source_revision": source_revision,
        "event_ts": event_ts,
        "payload_json": payload_text,
    }


def _write_parquet_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    data: bytes = sink.getvalue().to_pybytes()
    return data


class CanonicalStore:
    """Immutable local canonical store rooted at ``<data>/canonical/<provider>``."""

    def __init__(
        self,
        root: str | Path,
        *,
        provider: str = "synthetic",
        synthetic: bool = False,
        rights_scope_id: str = "synthetic-local",
        lineage: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.provider = provider
        self.synthetic = synthetic
        self.rights_scope_id = rights_scope_id
        self.lineage: dict[str, Any] = dict(lineage or {})
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_provider(
        cls,
        canonical_root: str | Path,
        *,
        provider: str,
        **kwargs: Any,
    ) -> CanonicalStore:
        return cls(Path(canonical_root) / provider, provider=provider, **kwargs)

    def partition_dir(self, table: str, asset_id: str, session_date: str) -> Path:
        if table not in TABLE_SCHEMAS:
            raise ConfigError(f"unknown canonical table: {table}")
        return self.root / table / asset_id / session_date

    def partition_path(self, table: str, asset_id: str, session_date: str) -> Path:
        return self.partition_dir(table, asset_id, session_date) / "part-00000.parquet"

    def partition_manifest_path(self, table: str, asset_id: str, session_date: str) -> Path:
        return self.partition_dir(table, asset_id, session_date) / "manifest.json"

    def _partition_manifest(
        self,
        *,
        table: str,
        asset_id: str,
        session_date: str,
        rel_path: str,
        sha256: str,
        row_count: int,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        event_values: list[datetime] = []
        available_values: list[datetime] = []
        for row in rows:
            event_value = row.get("event_ts")
            if isinstance(event_value, datetime):
                event_values.append(event_value)
            available_value = row.get("available_ts")
            if isinstance(available_value, datetime):
                available_values.append(available_value)
        revisions = sorted(
            {
                str(row.get("source_revision"))
                for row in rows
                if row.get("source_revision") is not None
            }
        )
        return {
            "schema_version": CANONICAL_SCHEMA_VERSION,
            "table": table,
            "provider": self.provider,
            "asset_id": asset_id,
            "session_date": session_date,
            "path": rel_path,
            "sha256": sha256,
            "row_count": row_count,
            "min_event_ts": format_utc(min(event_values)) if event_values else None,
            "max_event_ts": format_utc(max(event_values)) if event_values else None,
            "min_available_ts": (
                format_utc(min(available_values)) if available_values else None
            ),
            "max_available_ts": (
                format_utc(max(available_values)) if available_values else None
            ),
            "source_revisions": revisions,
            "synthetic": self.synthetic,
            "rights_scope_id": self.rights_scope_id,
            "lineage": self.lineage,
        }

    def write_table(
        self,
        table: str,
        rows: Iterable[Mapping[str, Any]],
        *,
        overwrite: bool = False,
    ) -> list[PartitionWrite]:
        """Write deterministically grouped Parquet partitions; idempotent on identical bytes."""

        if table not in TABLE_SCHEMAS:
            raise ConfigError(f"unknown canonical table: {table}")
        schema = schema_for(table)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for raw_row in rows:
            row = _validated_row(table, raw_row)
            asset_id, session_date = _partition_keys(row)
            grouped.setdefault((asset_id, session_date), []).append(row)

        writes: list[PartitionWrite] = []
        for (asset_id, session_date), group in sorted(grouped.items()):
            group.sort(
                key=lambda item: tuple(
                    _sort_value(item.get(field))
                    for field in TABLE_PRIMARY_KEYS[table]
                )
                + (_sort_value(item.get("record_hash")),)
            )
            arrow_table = pa.Table.from_pylist(group, schema=schema)
            parquet_bytes = _write_parquet_bytes(arrow_table)
            digest = sha256_bytes(parquet_bytes)
            final_path = self.partition_path(table, asset_id, session_date)
            manifest_path = self.partition_manifest_path(table, asset_id, session_date)
            rel_path = final_path.relative_to(self.root).as_posix()
            manifest = self._partition_manifest(
                table=table,
                asset_id=asset_id,
                session_date=session_date,
                rel_path=rel_path,
                sha256=digest,
                row_count=len(group),
                rows=group,
            )
            if final_path.exists():
                existing_digest = sha256_bytes(final_path.read_bytes())
                if existing_digest != digest:
                    if not overwrite:
                        raise ArtifactError(
                            f"refusing to overwrite immutable partition {final_path}"
                        )
                    atomic_write_bytes(final_path, parquet_bytes)
                    atomic_write_json(manifest_path, manifest, canonical=True)
                    writes.append(
                        PartitionWrite(
                            table=table,
                            asset_id=asset_id,
                            session_date=session_date,
                            path=final_path,
                            manifest_path=manifest_path,
                            sha256=digest,
                            row_count=len(group),
                            changed=True,
                        )
                    )
                    continue
                if not manifest_path.exists():
                    atomic_write_json(manifest_path, manifest, canonical=True)
                writes.append(
                    PartitionWrite(
                        table=table,
                        asset_id=asset_id,
                        session_date=session_date,
                        path=final_path,
                        manifest_path=manifest_path,
                        sha256=digest,
                        row_count=len(group),
                        changed=False,
                    )
                )
                continue
            atomic_write_bytes(final_path, parquet_bytes)
            atomic_write_json(manifest_path, manifest, canonical=True)
            writes.append(
                PartitionWrite(
                    table=table,
                    asset_id=asset_id,
                    session_date=session_date,
                    path=final_path,
                    manifest_path=manifest_path,
                    sha256=digest,
                    row_count=len(group),
                    changed=True,
                )
            )
        return writes

    def list_partitions(self, *, table: str | None = None) -> list[dict[str, Any]]:
        """Scan partition manifests deterministically; ignores temp/orphan files."""

        base = self.root / table if table is not None else self.root
        if not base.exists():
            return []
        manifests: list[dict[str, Any]] = []
        for manifest_path in sorted(base.rglob("manifest.json")):
            if manifest_path == self.root / "manifest.json":
                continue
            try:
                import json

                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and "table" in payload and "sha256" in payload:
                manifests.append(payload)
        manifests.sort(
            key=lambda item: (
                str(item.get("table")),
                str(item.get("asset_id")),
                str(item.get("session_date")),
            )
        )
        return manifests

    def partition_files(
        self,
        table: str,
        *,
        asset_id: str | None = None,
        session_date: str | None = None,
    ) -> list[Path]:
        table_root = self.root / table
        if not table_root.exists():
            return []
        paths = sorted(table_root.glob("*/*/part-00000.parquet"))
        selected: list[Path] = []
        for path in paths:
            parts = path.relative_to(table_root).parts
            if asset_id is not None and parts[0] != asset_id:
                continue
            if session_date is not None and parts[1] != session_date:
                continue
            selected.append(path)
        return selected

    def read_arrow_table(
        self,
        table: str,
        *,
        asset_id: str | None = None,
        session_date: str | None = None,
    ) -> pa.Table:
        files = self.partition_files(table, asset_id=asset_id, session_date=session_date)
        schema = schema_for(table)
        if not files:
            return pa.Table.from_pylist([], schema=schema)
        tables = [pq.read_table(path) for path in files]
        return pa.concat_tables(tables, promote_options="default")

    def read_table(
        self,
        table: str,
        *,
        asset_id: str | None = None,
        session_date: str | None = None,
    ) -> list[dict[str, Any]]:
        return [dict(row) for row in self.read_arrow_table(
            table, asset_id=asset_id, session_date=session_date
        ).to_pylist()]

    def verify_partitions(self) -> list[dict[str, Any]]:
        """Check every partition file hash against its manifest."""

        results: list[dict[str, Any]] = []
        for manifest in self.list_partitions():
            path = self.root / str(manifest.get("path", ""))
            if not path.is_file():
                results.append(
                    {
                        "table": manifest.get("table"),
                        "asset_id": manifest.get("asset_id"),
                        "session_date": manifest.get("session_date"),
                        "path": str(path),
                        "ok": False,
                        "reason": "missing_file",
                    }
                )
                continue
            actual = sha256_bytes(path.read_bytes())
            expected = str(manifest.get("sha256"))
            results.append(
                {
                    "table": manifest.get("table"),
                    "asset_id": manifest.get("asset_id"),
                    "session_date": manifest.get("session_date"),
                    "path": str(path),
                    "ok": actual == expected,
                    "expected_sha256": expected,
                    "actual_sha256": actual,
                    "reason": None if actual == expected else "sha256_mismatch",
                }
            )
        return results

    def write_dataset_manifest(self, *, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        partitions = self.list_partitions()
        table_counts: dict[str, int] = {}
        for manifest in partitions:
            table_name = str(manifest.get("table"))
            table_counts[table_name] = table_counts.get(table_name, 0) + int(
                manifest.get("row_count", 0)
            )
        partition_index = [
            {
                "table": manifest.get("table"),
                "asset_id": manifest.get("asset_id"),
                "session_date": manifest.get("session_date"),
                "path": manifest.get("path"),
                "sha256": manifest.get("sha256"),
                "row_count": manifest.get("row_count"),
                "source_revisions": manifest.get("source_revisions", []),
            }
            for manifest in partitions
        ]
        descriptor = {
            "partitions": partition_index,
            "table_row_counts": dict(sorted(table_counts.items())),
            "provider": self.provider,
            "synthetic": self.synthetic,
            "rights_scope_id": self.rights_scope_id,
            "lineage": self.lineage,
        }
        dataset_sha256 = canonical_json_sha256(descriptor)
        payload: dict[str, Any] = {
            "schema_version": CANONICAL_SCHEMA_VERSION,
            "provider": self.provider,
            "synthetic": self.synthetic,
            "rights_scope_id": self.rights_scope_id,
            "lineage": self.lineage,
            "partition_count": len(partitions),
            "table_row_counts": dict(sorted(table_counts.items())),
            "partitions": partition_index,
            "dataset_sha256": dataset_sha256,
        }
        if extra:
            for key, value in extra.items():
                if key not in payload:
                    payload[key] = value
        manifest_path = self.root / "manifest.json"
        atomic_write_json(manifest_path, payload, canonical=True)
        return payload

    def dataset_manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def clone_with_lineage(self, lineage: Mapping[str, Any]) -> CanonicalStore:
        cloned = copy.deepcopy(self)
        cloned.lineage = dict(lineage)
        return cloned
