"""Chronological split builder with window purge, embargo and sealed-holdout guards."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ..config import config_raw
from ..exceptions import ConfigError, GateError
from ..provenance import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_bytes,
)
from ..types import OPERATOR_RIGHTS_SCOPE, LoadedConfig
from .asof import write_asset_manifest_rows
from .calendar import decision_times, local_session_date, session_bounds_open_close
from .store import CanonicalStore

SAMPLE_SCHEMA = pa.schema(
    [
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("t", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("context_start_ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("feature_warmup_start_ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("label_end_ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("label_available_ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("fold", pa.string(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
        pa.field("snapshot_hash", pa.string(), nullable=False),
    ],
    metadata={
        b"mjepa.schema_version": b"1.0",
        b"mjepa.table": b"sample_manifest",
    },
)

SYNTHETIC_FOLD_RANGES: dict[str, dict[str, tuple[int, int]]] = {
    "D1": {
        "train": (0, 40),
        "validation": (40, 50),
        "calibration": (50, 60),
        "evaluation": (60, 80),
    },
    "D2": {
        "train": (0, 60),
        "validation": (60, 70),
        "calibration": (70, 80),
        "evaluation": (80, 100),
    },
    "D3": {
        "train": (0, 80),
        "validation": (80, 90),
        "calibration": (90, 100),
        "evaluation": (100, 120),
    },
    "F": {
        "train": (0, 100),
        "validation": (100, 110),
        "calibration": (110, 120),
        "evaluation": (120, 160),
    },
}

ROLE_ORDER = ("train", "validation", "calibration", "evaluation")


def fold_ranges(
    config: LoadedConfig,
    fold_id: str,
    *,
    synthetic: bool,
) -> dict[str, tuple[Any, Any]]:
    raw = config_raw(config)
    if synthetic:
        if fold_id not in SYNTHETIC_FOLD_RANGES:
            raise ConfigError(f"unknown synthetic fold: {fold_id}")
        return dict(SYNTHETIC_FOLD_RANGES[fold_id])
    evaluation = raw.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ConfigError("config.evaluation is missing")
    folds = evaluation.get("folds")
    if not isinstance(folds, list):
        raise ConfigError("config.evaluation.folds is missing")
    for fold in folds:
        if isinstance(fold, Mapping) and fold.get("id") == fold_id:
            return {
                role: (str(fold[role][0]), str(fold[role][1]))
                for role in ROLE_ORDER
            }
    raise ConfigError(f"unknown configured fold: {fold_id}")


def _session_dates_from_store(store: CanonicalStore) -> list[str]:
    bars = store.read_arrow_table("underlying_bars")
    if bars.num_rows == 0:
        return []
    values = {
        str(value)
        for value in bars.column("session_date").to_pylist()
        if value is not None and str(value) != "_all"
    }
    return sorted(values)


def _split_role_sessions(
    session_dates: Sequence[str],
    config: LoadedConfig,
    fold_id: str,
    *,
    synthetic: bool,
) -> dict[str, list[str]]:
    ranges = fold_ranges(config, fold_id, synthetic=synthetic)
    roles: dict[str, list[str]] = {role: [] for role in ROLE_ORDER}
    if synthetic:
        for role in ROLE_ORDER:
            start, end = ranges[role]
            indices = list(range(int(start), int(end)))
            eligible = indices[1:] if role != "train" else indices
            roles[role] = [
                session_dates[index] for index in eligible if index < len(session_dates)
            ]
        return roles
    for role in ROLE_ORDER:
        start_date, end_date = ranges[role]
        in_range = [
            session_date
            for session_date in session_dates
            if str(start_date) <= session_date < str(end_date)
        ]
        roles[role] = in_range[1:] if role != "train" else in_range
    return roles


def _jsonable_sample(row: Mapping[str, Any]) -> dict[str, Any]:
    def conv(value: Any) -> Any:
        if isinstance(value, datetime):
            return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        return value

    return {key: conv(value) for key, value in row.items()}


def _ensure_snapshot_hashes(
    store: CanonicalStore,
    config: LoadedConfig,
    asset_id: str,
    session_dates: Sequence[str],
) -> dict[tuple[str, datetime], dict[str, Any]]:
    """Return snapshot manifest rows keyed by (asset_id, decision_ts), building if needed."""

    existing = store.read_arrow_table(
        "snapshot_manifest", asset_id=asset_id
    ).to_pylist()
    have: dict[tuple[str, datetime], dict[str, Any]] = {}
    sessions_have: set[str] = set()
    for row in existing:
        session_id = str(row.get("session_id"))
        sessions_have.add(session_id)
        decision_ts = row.get("decision_ts")
        if isinstance(decision_ts, datetime):
            have[(asset_id, decision_ts)] = dict(row)
    missing_sessions = [
        session_date
        for session_date in session_dates
        if session_date not in sessions_have
    ]
    if missing_sessions:
        write_asset_manifest_rows(
            store, config, asset_id, missing_sessions
        )
    if missing_sessions:
        refreshed = store.read_arrow_table(
            "snapshot_manifest", asset_id=asset_id
        ).to_pylist()
        have = {}
        for row in refreshed:
            decision_ts = row.get("decision_ts")
            if isinstance(decision_ts, datetime):
                have[(asset_id, decision_ts)] = dict(row)
    return have


def build_split_samples(
    config: LoadedConfig,
    store: CanonicalStore,
    *,
    fold_id: str,
    synthetic: bool,
) -> dict[str, Any]:
    """Build fully purged/embargoed sample manifest for one chronological fold."""

    raw = config_raw(config)
    evaluation = raw.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ConfigError("config.evaluation is missing")
    sealed_holdout = str(evaluation.get("sealed_holdout", "F"))
    holdout_unlocked = bool(evaluation.get("holdout_unlocked", False))
    if fold_id == sealed_holdout and not holdout_unlocked:
        raise GateError(
            f"fold {fold_id} is the sealed holdout and is not unlocked; "
            "evaluation samples are unavailable"
        )
    session_dates = _session_dates_from_store(store)
    if not session_dates:
        raise ConfigError("canonical store has no underlying_bars session dates")
    roles = _split_role_sessions(
        session_dates, config, fold_id, synthetic=synthetic
    )
    data = raw.get("data")
    if not isinstance(data, Mapping):
        raise ConfigError("config.data is missing")
    interval_minutes = int(data["interval_minutes"])
    lookback_steps = int(data["lookback_steps"])
    warmup_steps = int(data["feature_warmup_steps"])
    horizon_steps = [int(value) for value in data["horizon_steps"]]
    max_horizon = max(horizon_steps)
    rights_scope_id = str(store.rights_scope_id or OPERATOR_RIGHTS_SCOPE)
    all_roles_by_session: dict[str, list[str]] = {}
    for role, dates in roles.items():
        for session_date in dates:
            all_roles_by_session.setdefault(session_date, []).append(role)

    samples: list[dict[str, Any]] = []
    assets = sorted(
        {
            str(value)
            for value in store.read_arrow_table("underlying_bars")
            .column("asset_id")
            .to_pylist()
            if value is not None
        }
    )
    for asset_id in assets:
        bars_rows = store.read_table("underlying_bars", asset_id=asset_id)
        bars_by_session: dict[str, dict[datetime, dict[str, Any]]] = {}
        for row in bars_rows:
            session_date = str(row.get("session_date"))
            event_ts = row.get("event_ts")
            if isinstance(event_ts, datetime):
                bars_by_session.setdefault(session_date, {})[event_ts] = row
        needed_sessions = sorted(
            session_date
            for session_date in session_dates
            if session_date in bars_by_session
        )
        snapshot_rows = _ensure_snapshot_hashes(
            store, config, asset_id, needed_sessions
        )
        for session_date in session_dates:
            roles_for_session = all_roles_by_session.get(session_date, [])
            if not roles_for_session:
                continue
            bars_by_ts = bars_by_session.get(session_date)
            if not bars_by_ts:
                continue
            times = decision_times(session_date, interval_minutes=interval_minutes)
            if not times:
                continue
            session_open, session_close = session_bounds_open_close(session_date)
            role = roles_for_session[0]
            for t_idx in range(len(times)):
                context_idx = t_idx - (lookback_steps - 1)
                warmup_idx = context_idx - warmup_steps
                label_idx = t_idx + max_horizon
                if warmup_idx < 0 or context_idx < 0 or label_idx >= len(times):
                    continue
                required_indices = range(warmup_idx, label_idx + 1)
                if any(times[index] not in bars_by_ts for index in required_indices):
                    continue
                future_availabilities = [
                    bars_by_ts[times[index]].get("available_ts")
                    for index in range(t_idx + 1, label_idx + 1)
                ]
                if any(not isinstance(ts, datetime) for ts in future_availabilities):
                    continue
                label_available_ts = max(
                    ts for ts in future_availabilities if isinstance(ts, datetime)
                )
                decision_ts = times[t_idx]
                context_start_ts = times[context_idx]
                feature_warmup_start_ts = times[warmup_idx]
                label_end_ts = times[label_idx]
                window_timestamps = (
                    context_start_ts,
                    feature_warmup_start_ts,
                    decision_ts,
                    label_end_ts,
                    label_available_ts,
                )
                if any(
                    local_session_date(ts).isoformat() != session_date
                    for ts in window_timestamps
                ):
                    continue
                if feature_warmup_start_ts < session_open or label_end_ts > session_close:
                    continue
                if label_available_ts > session_close:
                    continue
                snapshot_row = snapshot_rows.get((asset_id, decision_ts))
                if snapshot_row is None or not bool(snapshot_row.get("validity")):
                    continue
                samples.append(
                    {
                        "asset_id": asset_id,
                        "t": decision_ts,
                        "context_start_ts": context_start_ts,
                        "feature_warmup_start_ts": feature_warmup_start_ts,
                        "label_end_ts": label_end_ts,
                        "label_available_ts": label_available_ts,
                        "fold": fold_id,
                        "role": role,
                        "snapshot_hash": str(snapshot_row["snapshot_hash"]),
                    }
                )
    samples.sort(key=lambda row: (row["fold"], row["role"], row["asset_id"], row["t"]))
    role_counts = {
        role: sum(1 for row in samples if row["role"] == role) for role in ROLE_ORDER
    }
    session_ranges = {
        role: {
            "sessions": list(roles[role]),
            "count": len(roles[role]),
            "first": roles[role][0] if roles[role] else None,
            "last": roles[role][-1] if roles[role] else None,
        }
        for role in ROLE_ORDER
    }
    split_descriptor = {
        "fold": fold_id,
        "synthetic": synthetic,
        "role_counts": role_counts,
        "samples": [_jsonable_sample(row) for row in samples],
        "session_ranges": session_ranges,
    }
    split_sha256 = canonical_json_sha256(split_descriptor)
    return {
        "fold": fold_id,
        "synthetic": synthetic,
        "rights_scope_id": rights_scope_id,
        "samples": samples,
        "role_counts": role_counts,
        "session_ranges": session_ranges,
        "split_sha256": split_sha256,
        "sealed_holdout": sealed_holdout,
        "holdout_unlocked": holdout_unlocked,
        "config_sha256": config.sha256,
    }


def _split_output_dir(config: LoadedConfig, fold_id: str, *, synthetic: bool) -> Path:
    suffix = "synthetic" if synthetic else "real"
    return config.data_dir / "splits" / f"{fold_id}_{suffix}"


def write_split_samples(
    config: LoadedConfig,
    store: CanonicalStore,
    *,
    fold_id: str,
    synthetic: bool,
) -> dict[str, Any]:
    result = build_split_samples(
        config, store, fold_id=fold_id, synthetic=synthetic
    )
    output_dir = _split_output_dir(config, fold_id, synthetic=synthetic)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = result["samples"]
    arrow_table = pa.Table.from_pylist(samples, schema=SAMPLE_SCHEMA)
    sink = pa.BufferOutputStream()
    pq.write_table(arrow_table, sink, compression="zstd")
    parquet_bytes = sink.getvalue().to_pybytes()
    parquet_sha256 = sha256_bytes(parquet_bytes)
    parquet_path = output_dir / "samples.parquet"
    atomic_write_bytes(parquet_path, parquet_bytes)
    manifest = {
        "schema_version": "1.0",
        "fold": fold_id,
        "synthetic": synthetic,
        "rights_scope_id": result["rights_scope_id"],
        "config_sha256": result["config_sha256"],
        "split_sha256": result["split_sha256"],
        "samples_parquet_sha256": parquet_sha256,
        "sample_count": len(samples),
        "role_counts": result["role_counts"],
        "session_ranges": result["session_ranges"],
        "sealed_holdout": result["sealed_holdout"],
        "holdout_unlocked": result["holdout_unlocked"],
        "files": {
            "samples.parquet": {
                "sha256": parquet_sha256,
                "rows": len(samples),
                "bytes": len(parquet_bytes),
            }
        },
        "notes": [
            "same split applied to all assets; context/warmup/label windows purged",
            "one leading session excluded from validation/calibration/evaluation",
            "primary labels do not cross sessions/overnight",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        "status": "built",
        "fold": fold_id,
        "synthetic": synthetic,
        "output_dir": str(output_dir),
        "samples_path": str(parquet_path),
        "manifest_path": str(manifest_path),
        "split_sha256": result["split_sha256"],
        "samples_parquet_sha256": parquet_sha256,
        "sample_count": len(samples),
        "role_counts": result["role_counts"],
        "session_ranges": result["session_ranges"],
        "sealed_holdout": result["sealed_holdout"],
        "holdout_unlocked": result["holdout_unlocked"],
        "rights_scope_id": result["rights_scope_id"],
    }


def load_split_samples(
    config: LoadedConfig,
    *,
    fold_id: str,
    synthetic: bool,
    allow_sealed: bool = False,
) -> dict[str, Any]:
    raw = config_raw(config)
    evaluation = raw.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ConfigError("config.evaluation is missing")
    sealed_holdout = str(evaluation.get("sealed_holdout", "F"))
    holdout_unlocked = bool(evaluation.get("holdout_unlocked", False))
    if fold_id == sealed_holdout and not holdout_unlocked and not allow_sealed:
        raise GateError(
            f"fold {fold_id} is sealed and holdout_unlocked is false"
        )
    output_dir = _split_output_dir(config, fold_id, synthetic=synthetic)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigError(f"split manifest not found: {manifest_path}")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parquet_path = output_dir / "samples.parquet"
    table = pq.read_table(parquet_path)
    return {
        "manifest": manifest,
        "samples": [dict(row) for row in table.to_pylist()],
    }


__all__ = [
    "ROLE_ORDER",
    "SAMPLE_SCHEMA",
    "SYNTHETIC_FOLD_RANGES",
    "build_split_samples",
    "fold_ranges",
    "load_split_samples",
    "write_split_samples",
]
