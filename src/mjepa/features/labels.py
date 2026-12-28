"""Forward label constructions, horizon masks and separate label manifests (doc 06)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import config_raw
from ..data.calendar import decision_times
from ..data.ingest import canonical_store_for_config
from ..data.splits import load_split_samples, write_split_samples
from ..exceptions import ConfigError, RightsError
from ..provenance import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_bytes
from ..types import LoadedConfig

TARGET_VERSION = "labels-v1"
LABEL_SCHEMA = pa.schema(
    [
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("decision_ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("fold", pa.string(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
        pa.field("horizon_steps", pa.int32(), nullable=False),
        pa.field("target_version", pa.string(), nullable=False),
        pa.field("R_H", pa.float64(), nullable=True),
        pa.field("RV_H", pa.float64(), nullable=True),
        pa.field("Y_H", pa.float64(), nullable=True),
        pa.field("label_end_ts", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("label_available_ts", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("valid", pa.bool_(), nullable=False),
        pa.field("invalid_reason", pa.string(), nullable=True),
    ],
    metadata={
        b"mjepa.schema_version": b"1.0",
        b"mjepa.table": b"labels",
        b"mjepa.target_version": TARGET_VERSION.encode(),
    },
)


def compute_labels_for_session(
    *,
    asset_id: str,
    session_date: str,
    fold: str,
    role: str,
    bars_rows: Sequence[Mapping[str, Any]],
    decision_ts_list: Sequence[datetime] | None = None,
    horizons: Sequence[int] = (1, 3, 6, 12),
    interval_minutes: int = 5,
    rv_floor: float = 1e-12,
) -> list[dict[str, Any]]:
    """Compute label rows from same-session bars; invalid horizons stay masked."""

    times = (
        list(decision_ts_list)
        if decision_ts_list is not None
        else decision_times(session_date, interval_minutes=interval_minutes)
    )
    bars_by_ts: dict[datetime, Mapping[str, Any]] = {}
    for row in bars_rows:
        if row.get("session_date") not in {None, session_date}:
            continue
        event_ts = row.get("event_ts")
        if isinstance(event_ts, datetime):
            bars_by_ts[event_ts] = row
    rows: list[dict[str, Any]] = []
    for index, decision_ts in enumerate(times):
        for horizon in horizons:
            label_index = index + int(horizon)
            label_end_ts = times[label_index] if label_index < len(times) else None
            if label_index >= len(times):
                rows.append(
                    {
                        "asset_id": asset_id,
                        "decision_ts": decision_ts,
                        "session_date": session_date,
                        "fold": fold,
                        "role": role,
                        "horizon_steps": int(horizon),
                        "target_version": TARGET_VERSION,
                        "R_H": None,
                        "RV_H": None,
                        "Y_H": None,
                        "label_end_ts": None,
                        "label_available_ts": None,
                        "valid": False,
                        "invalid_reason": "label_beyond_session",
                    }
                )
                continue
            needed_times = [times[step] for step in range(index, label_index + 1)]
            missing = [ts for ts in needed_times if ts not in bars_by_ts]
            if missing:
                rows.append(
                    {
                        "asset_id": asset_id,
                        "decision_ts": decision_ts,
                        "session_date": session_date,
                        "fold": fold,
                        "role": role,
                        "horizon_steps": int(horizon),
                        "target_version": TARGET_VERSION,
                        "R_H": None,
                        "RV_H": None,
                        "Y_H": None,
                        "label_end_ts": label_end_ts,
                        "label_available_ts": None,
                        "valid": False,
                        "invalid_reason": "missing_future_bar",
                    }
                )
                continue
            closes: list[float] = []
            invalid_price = False
            for ts in needed_times:
                value = bars_by_ts[ts].get("close")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    invalid_price = True
                    break
                number = float(value)
                if not math.isfinite(number) or number <= 0.0:
                    invalid_price = True
                    break
                closes.append(number)
            if invalid_price:
                rows.append(
                    {
                        "asset_id": asset_id,
                        "decision_ts": decision_ts,
                        "session_date": session_date,
                        "fold": fold,
                        "role": role,
                        "horizon_steps": int(horizon),
                        "target_version": TARGET_VERSION,
                        "R_H": None,
                        "RV_H": None,
                        "Y_H": None,
                        "label_end_ts": label_end_ts,
                        "label_available_ts": None,
                        "valid": False,
                        "invalid_reason": "invalid_price",
                    }
                )
                continue
            returns = [
                math.log(closes[step] / closes[step - 1])
                for step in range(1, len(closes))
            ]
            r_h = float(sum(returns))
            rv_h = float(sum(value * value for value in returns))
            y_h = math.log(max(rv_h, rv_floor))
            future_avail = [
                bars_by_ts[ts].get("available_ts") for ts in needed_times[1:]
            ]
            if any(not isinstance(value, datetime) for value in future_avail):
                label_available_ts = None
                valid = False
                reason: str | None = "missing_availability"
            else:
                label_available_ts = max(
                    value for value in future_avail if isinstance(value, datetime)
                )
                valid = True
                reason = None
            rows.append(
                {
                    "asset_id": asset_id,
                    "decision_ts": decision_ts,
                    "session_date": session_date,
                    "fold": fold,
                    "role": role,
                    "horizon_steps": int(horizon),
                    "target_version": TARGET_VERSION,
                    "R_H": r_h,
                    "RV_H": rv_h,
                    "Y_H": y_h,
                    "label_end_ts": label_end_ts,
                    "label_available_ts": label_available_ts,
                    "valid": valid,
                    "invalid_reason": reason,
                }
            )
    return rows


def fit_regime_thresholds(
    label_rows: Sequence[Mapping[str, Any]],
    *,
    horizon_steps: int = 6,
    asset_id: str | None = None,
    min_asset_observations: int = 200,
) -> dict[str, float]:
    """Train-only 20th/80th Y quantiles per asset with pooled fallback."""

    valid_rows = [
        row
        for row in label_rows
        if row.get("valid") and row.get("horizon_steps") == horizon_steps
        and row.get("Y_H") is not None
        and (asset_id is None or row.get("asset_id") == asset_id)
    ]
    values = np.asarray([float(row["Y_H"]) for row in valid_rows], dtype=np.float64)
    if values.size == 0:
        return {"low_log_rv": float("nan"), "high_log_rv": float("nan")}
    if values.size < min_asset_observations and asset_id is not None:
        return {"low_log_rv": float("nan"), "high_log_rv": float("nan")}
    return {
        "low_log_rv": float(np.quantile(values, 0.2, method="linear")),
        "high_log_rv": float(np.quantile(values, 0.8, method="linear")),
    }


def apply_regime_labels(
    y_values: Sequence[float], thresholds: Mapping[str, float]
) -> list[str]:
    low = float(thresholds["low_log_rv"])
    high = float(thresholds["high_log_rv"])
    if not (math.isfinite(low) and math.isfinite(high)):
        return ["unavailable"] * len(y_values)
    result: list[str] = []
    for value in y_values:
        number = float(value)
        if number > high:
            result.append("expansion")
        elif number < low:
            result.append("compression")
        else:
            result.append("middle")
    return result


def _write_parquet_deterministic(path: Path, table: pa.Table) -> str:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    data: bytes = sink.getvalue().to_pybytes()
    digest = sha256_bytes(data)
    atomic_write_bytes(path, data)
    return digest


def _load_split_manifest(config: LoadedConfig, fold_id: str, *, synthetic: bool) -> dict[str, Any]:
    try:
        loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        manifest = loaded["manifest"]
        return dict(manifest) if isinstance(manifest, Mapping) else {}
    except ConfigError:
        result = write_split_samples(
            config,
            canonical_store_for_config(
                config,
                provider="synthetic",
                synthetic=True,
                rights_scope_id="synthetic-local",
            ),
            fold_id=fold_id,
            synthetic=synthetic,
        )
        import json

        return dict(json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8")))


def labels_dir(config: LoadedConfig, fold_id: str, *, synthetic: bool) -> Path:
    suffix = "synthetic" if synthetic else "real"
    return config.data_dir / "labels" / f"{fold_id}_{suffix}"


def load_labels(
    config: LoadedConfig, *, fold_id: str = "D1", synthetic: bool = True
) -> list[dict[str, Any]]:
    if not synthetic:
        raise RightsError("real-data labels require written rights confirmation")
    path = labels_dir(config, fold_id, synthetic=synthetic) / "labels.parquet"
    if not path.is_file():
        raise ConfigError(f"label table not found: {path}")
    return [dict(row) for row in pq.read_table(path).to_pylist()]


def build_labels(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError(
            "real-data label build requires written rights confirmation and approved splits"
        )
    raw = config_raw(config)
    data_cfg = raw["data"]
    evaluation_cfg = raw["evaluation"]
    assert isinstance(data_cfg, Mapping)
    assert isinstance(evaluation_cfg, Mapping)
    split_manifest = _load_split_manifest(config, fold_id, synthetic=synthetic)
    ranges = split_manifest.get("session_ranges", {})
    role_by_session: dict[str, str] = {}
    if isinstance(ranges, Mapping):
        for role, info in ranges.items():
            if isinstance(info, Mapping):
                for session_date in info.get("sessions", []):
                    role_by_session.setdefault(str(session_date), str(role))
    fold_sessions = sorted(role_by_session)
    if not fold_sessions:
        # Derive roles from session date ranges via split manifest fallback keys.
        raise ConfigError("split manifest has no eligible sessions")
    store = canonical_store_for_config(
        config,
        provider="synthetic",
        synthetic=True,
        rights_scope_id="synthetic-local",
    )
    assets = sorted(
        {
            str(value)
            for value in store.read_arrow_table("underlying_bars")
            .column("asset_id")
            .to_pylist()
            if value is not None
        }
    )
    interval_minutes = int(data_cfg["interval_minutes"])
    horizons = [int(value) for value in data_cfg["horizon_steps"]]
    rv_floor = float(evaluation_cfg["rv_floor"])
    all_rows: list[dict[str, Any]] = []
    for asset_id in assets:
        bars_rows = store.read_table("underlying_bars", asset_id=asset_id)
        by_session: dict[str, list[dict[str, Any]]] = {}
        for row in bars_rows:
            by_session.setdefault(str(row.get("session_date")), []).append(row)
        for session_date in fold_sessions:
            if session_date not in by_session:
                continue
            rows = compute_labels_for_session(
                asset_id=asset_id,
                session_date=session_date,
                fold=fold_id,
                role=role_by_session.get(session_date, "unassigned"),
                bars_rows=by_session[session_date],
                horizons=horizons,
                interval_minutes=interval_minutes,
                rv_floor=rv_floor,
            )
            all_rows.extend(rows)
    all_rows.sort(
        key=lambda row: (
            row["asset_id"],
            row["decision_ts"],
            int(row["horizon_steps"]),
        )
    )
    out_dir = labels_dir(config, fold_id, synthetic=synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(all_rows, schema=LABEL_SCHEMA)
    parquet_path = out_dir / "labels.parquet"
    parquet_hash = _write_parquet_deterministic(parquet_path, table)
    valid_rows = [row for row in all_rows if row["valid"]]
    role_counts: dict[str, int] = {}
    valid_role_counts: dict[str, int] = {}
    for row in all_rows:
        role = str(row["role"])
        role_counts[role] = role_counts.get(role, 0) + 1
        if row["valid"]:
            valid_role_counts[role] = valid_role_counts.get(role, 0) + 1
    primary_horizon = int(data_cfg["primary_horizon_steps"])
    threshold_asset: dict[str, dict[str, float]] = {}
    train_rows = [row for row in all_rows if row["role"] == "train" and row["valid"]]
    pooled = fit_regime_thresholds(
        train_rows, horizon_steps=primary_horizon, asset_id=None
    )
    for asset_id in assets:
        per_asset = fit_regime_thresholds(
            train_rows,
            horizon_steps=primary_horizon,
            asset_id=asset_id,
            min_asset_observations=200,
        )
        threshold_asset[asset_id] = (
            per_asset if math.isfinite(per_asset["low_log_rv"]) else pooled
        )
    manifest = {
        "schema_version": "1.0",
        "target_version": TARGET_VERSION,
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "config_sha256": config.sha256,
        "split_manifest_sha256": split_manifest.get("split_sha256"),
        "parquet_sha256": parquet_hash,
        "row_count": len(all_rows),
        "valid_row_count": len(valid_rows),
        "invalid_row_count": len(all_rows) - len(valid_rows),
        "role_counts": role_counts,
        "valid_role_counts": valid_role_counts,
        "horizons": horizons,
        "primary_horizon_steps": primary_horizon,
        "rv_floor": rv_floor,
        "label_contract": {
            "R_H": "sum log returns over H same-session bars",
            "RV_H": "sum squared log returns over H bars",
            "Y_H": "ln(max(RV_H,rv_floor))",
            "targets_separate_from_features": True,
            "no_overnight": True,
        },
        "regime_thresholds_train_only": threshold_asset,
        "notes": [
            "labels are separate immutable table; never part of feature inputs",
            "availability recorded from last future bar; invalid horizons masked, not imputed",
            "synthetic fold sealed F refused by split loader",
        ],
    }
    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        "status": "built",
        "fold": fold_id,
        "synthetic": True,
        "target_version": TARGET_VERSION,
        "labels_path": str(parquet_path),
        "manifest_path": str(manifest_path),
        "parquet_sha256": parquet_hash,
        "row_count": len(all_rows),
        "valid_row_count": len(valid_rows),
        "role_counts": role_counts,
        "valid_role_counts": valid_role_counts,
        "horizons": horizons,
        "primary_horizon_steps": primary_horizon,
        "target_config_hash": canonical_json_sha256(
            {"horizons": horizons, "rv_floor": rv_floor, "target_version": TARGET_VERSION}
        ),
    }


__all__ = [
    "LABEL_SCHEMA",
    "TARGET_VERSION",
    "apply_regime_labels",
    "build_labels",
    "compute_labels_for_session",
    "fit_regime_thresholds",
    "labels_dir",
    "load_labels",
]
