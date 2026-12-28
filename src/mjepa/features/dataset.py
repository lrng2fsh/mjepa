"""Per-day unnormalized surface/context dataset and fold-only normalized features."""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..config import config_raw
from ..data.asof import build_session_snapshots
from ..data.ingest import canonical_store_for_config
from ..data.splits import load_split_samples, write_split_samples
from ..exceptions import ConfigError, RightsError
from ..provenance import (
    atomic_write_json,
    canonical_json_sha256,
    sha256_file,
)
from ..types import LoadedConfig
from .context import ContextVector, compute_context
from .normalization import RobustScalerAccumulator, save_scaler
from .surface import SURFACE_CHANNELS, build_surface

SURFACE_FEATURE_VERSION = "surface-v1"
SURFACE_SHAPE = (2, 16, 8, 16)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _dt_to_unix_us(value: datetime) -> int:
    delta = value.astimezone(UTC) - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _unix_us_to_dt(value: int) -> datetime:
    microseconds = int(value)
    seconds, micros = divmod(microseconds, 1_000_000)
    return datetime.fromtimestamp(seconds, tz=UTC).replace(microsecond=micros)


def _write_npz_deterministic(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        os.close(fd)
    except OSError as exc:
        raise ConfigError(f"cannot create temporary npz file: {exc}") from exc
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for key in sorted(arrays):
                buffer = io.BytesIO()
                np.save(buffer, np.asarray(arrays[key]), allow_pickle=False)
                info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED
                archive.writestr(info, buffer.getvalue())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def _raw_feature_path(config: LoadedConfig, asset_id: str, session_date: str) -> Path:
    return (
        config.data_dir
        / "features"
        / "raw"
        / SURFACE_FEATURE_VERSION
        / asset_id
        / f"{session_date}.npz"
    )


def _fold_feature_dir(config: LoadedConfig, fold_id: str, *, synthetic: bool) -> Path:
    suffix = "synthetic" if synthetic else "real"
    return config.data_dir / "features" / f"{fold_id}_{suffix}"


def _fold_normalized_path(
    config: LoadedConfig,
    fold_id: str,
    asset_id: str,
    session_date: str,
    *,
    synthetic: bool,
) -> Path:
    return (
        _fold_feature_dir(config, fold_id, synthetic=synthetic)
        / "data"
        / asset_id
        / f"{session_date}.npz"
    )


def _load_split_manifest_for_features(
    config: LoadedConfig, fold_id: str, *, synthetic: bool
) -> dict[str, Any]:
    try:
        loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        return cast(dict[str, Any], loaded["manifest"])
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
        return cast(
            dict[str, Any],
            json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8")),
        )


def _role_sessions(split_manifest: Mapping[str, Any]) -> dict[str, list[str]]:
    ranges = split_manifest.get("session_ranges")
    if not isinstance(ranges, Mapping):
        return {}
    out: dict[str, list[str]] = {}
    for role, info in ranges.items():
        if isinstance(info, Mapping) and isinstance(info.get("sessions"), list):
            out[str(role)] = [str(item) for item in info["sessions"]]
    return out


def _asset_ids(store: Any) -> list[str]:
    table = store.read_arrow_table("underlying_bars")
    return sorted(
        {str(value) for value in table.column("asset_id").to_pylist() if value is not None}
    )


def _session_dates(store: Any) -> list[str]:
    table = store.read_arrow_table("underlying_bars")
    return sorted(
        {
            str(value)
            for value in table.column("session_date").to_pylist()
            if value is not None and str(value) != "_all"
        }
    )


def _instruments_by_asset(
    store: Any, assets: Sequence[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for asset_id in assets:
        rows = store.read_table("instruments", asset_id=asset_id)
        result[asset_id] = {
            str(row["instrument_id"]): dict(row) for row in rows
        }
    return result


def _build_raw_session(
    *,
    config: LoadedConfig,
    store: Any,
    asset_id: str,
    session_date: str,
    instruments: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    snapshots = build_session_snapshots(store, config, asset_id, session_date)
    bars_rows = store.read_table(
        "underlying_bars", asset_id=asset_id, session_date=session_date
    )
    interval_minutes = int(config.raw["data"]["interval_minutes"])  # type: ignore[index]
    min_surface_coverage = float(config.raw["data"]["min_surface_coverage"])  # type: ignore[index]
    count = len(snapshots)
    surface_values = np.zeros((count, *SURFACE_SHAPE), dtype=np.float32)
    surface_mask = np.zeros((count, *SURFACE_SHAPE), dtype=bool)
    context_values = np.zeros((count, 12), dtype=np.float32)
    context_mask = np.zeros((count, 12), dtype=bool)
    decision_us = np.zeros(count, dtype=np.int64)
    coverage = np.zeros(count, dtype=np.float32)
    bar_valid = np.zeros(count, dtype=bool)
    context_core_valid = np.zeros(count, dtype=bool)
    price_only_eligible = np.zeros(count, dtype=bool)
    primary_eligible = np.zeros(count, dtype=bool)
    snapshot_hash = np.empty(count, dtype="<U64")
    surface_hash = np.empty(count, dtype="<U64")
    reasons_total: dict[str, int] = {}
    surface_valid_counts = np.zeros(16, dtype=np.int64)
    context_valid_counts = np.zeros(12, dtype=np.int64)
    previous_state: dict[str, dict[str, float | None]] = {}

    for index, snapshot in enumerate(snapshots):
        decision_ts = snapshot["decision_ts"]
        decision_us[index] = _dt_to_unix_us(decision_ts)
        surface, next_state = build_surface(
            snapshot,
            instruments,
            config,
            previous_state=previous_state,
            universe_known=True,
        )
        previous_state = next_state
        context: ContextVector = compute_context(
            bars_rows,
            decision_ts,
            session_date=session_date,
            interval_minutes=interval_minutes,
            known_earnings_days=None,
        )
        surface_values[index] = surface.values.astype(np.float32)
        surface_mask[index] = surface.mask
        context_values[index] = context.values.astype(np.float32)
        context_mask[index] = context.mask
        coverage[index] = np.float32(surface.coverage)
        surface_hash[index] = surface.surface_hash
        snapshot_hash[index] = str(snapshot["snapshot_hash"])
        valid_bar = bool(snapshot["validity"] and snapshot["underlying_bar"] is not None)
        bar_valid[index] = valid_bar
        core_context = bool(np.all(context.mask[:11]))
        context_core_valid[index] = core_context
        price_only = bool(valid_bar and core_context)
        price_only_eligible[index] = price_only
        primary_eligible[index] = bool(
            price_only and surface.coverage >= min_surface_coverage
        )
        for reason, number in surface.invalid_reasons.items():
            reasons_total[reason] = reasons_total.get(reason, 0) + int(number)
        surface_valid_counts += surface.mask.sum(axis=(0, 1, 2))
        context_valid_counts += context.mask.sum(axis=0)

    arrays = {
        "surface_values": surface_values,
        "surface_mask": surface_mask,
        "context_values": context_values,
        "context_mask": context_mask,
        "decision_ts_us": decision_us,
        "coverage": coverage,
        "bar_valid": bar_valid,
        "context_core_valid": context_core_valid,
        "price_only_eligible": price_only_eligible,
        "primary_eligible": primary_eligible,
        "snapshot_hash": snapshot_hash,
        "surface_hash": surface_hash,
    }
    path = _raw_feature_path(config, asset_id, session_date)
    digest = _write_npz_deterministic(path, arrays)
    stats = {
        "asset_id": asset_id,
        "session_date": session_date,
        "snapshot_count": count,
        "bar_valid_count": int(bar_valid.sum()),
        "price_only_eligible_count": int(price_only_eligible.sum()),
        "primary_eligible_count": int(primary_eligible.sum()),
        "coverage_mean": float(np.mean(coverage)) if count else 0.0,
        "coverage_min": float(np.min(coverage)) if count else 0.0,
        "coverage_max": float(np.max(coverage)) if count else 0.0,
        "invalid_reasons": reasons_total,
        "surface_valid_counts": [int(x) for x in surface_valid_counts],
        "context_valid_counts": [int(x) for x in context_valid_counts],
        "file": {
            "path": path.relative_to(config.data_dir / "features").as_posix(),
            "sha256": digest,
            "bytes": path.stat().st_size,
            "decisions": count,
        },
    }
    return stats, arrays


def build_features(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    """Build raw per-day tensors and fold-only normalized feature datasets."""

    if not synthetic:
        raise RightsError(
            "real-data features require written rights confirmation and approved canonical data"
        )
    raw = config_raw(config)
    store = canonical_store_for_config(
        config,
        provider="synthetic",
        synthetic=True,
        rights_scope_id="synthetic-local",
    )
    split_manifest = _load_split_manifest_for_features(
        config, fold_id, synthetic=synthetic
    )
    roles = _role_sessions(split_manifest)
    role_by_session: dict[str, str] = {}
    for role, sessions in roles.items():
        for session_date in sessions:
            role_by_session.setdefault(session_date, role)
    fold_sessions = sorted(role_by_session)
    assets = _asset_ids(store)
    all_sessions = _session_dates(store)
    if not assets or not all_sessions:
        raise ConfigError("canonical store has no underlying bars")
    instruments = _instruments_by_asset(store, assets)
    data_cfg = raw["data"]
    surface_cfg = raw["surface"]
    assert isinstance(data_cfg, Mapping)
    assert isinstance(surface_cfg, Mapping)
    _ = data_cfg

    raw_manifest_path = (
        config.data_dir / "features" / "raw" / SURFACE_FEATURE_VERSION / "manifest.json"
    )
    raw_file_entries: dict[str, dict[str, Any]] = {}
    raw_stats: dict[tuple[str, str], dict[str, Any]] = {}
    aggregate_surface_valid = np.zeros(16, dtype=np.int64)
    aggregate_context_valid = np.zeros(12, dtype=np.int64)
    aggregate_reasons: dict[str, int] = {}
    total_decisions = 0
    total_cells_per_channel = 0
    total_context_rows = 0
    for asset_id in assets:
        for session_date in all_sessions:
            stats, _ = _build_raw_session(
                config=config,
                store=store,
                asset_id=asset_id,
                session_date=session_date,
                instruments=instruments[asset_id],
            )
            raw_stats[(asset_id, session_date)] = stats
            raw_file_entries[f"{asset_id}/{session_date}"] = stats["file"]
            aggregate_surface_valid += np.asarray(
                stats["surface_valid_counts"], dtype=np.int64
            )
            aggregate_context_valid += np.asarray(
                stats["context_valid_counts"], dtype=np.int64
            )
            for reason, number in stats["invalid_reasons"].items():
                aggregate_reasons[reason] = aggregate_reasons.get(reason, 0) + int(number)
            total_decisions += int(stats["snapshot_count"])
            total_cells_per_channel += int(stats["snapshot_count"]) * 256
            total_context_rows += int(stats["snapshot_count"])
    raw_descriptor = {
        "schema_version": "1.0",
        "feature_version": SURFACE_FEATURE_VERSION,
        "config_sha256": config.sha256,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "surface_shape": list(SURFACE_SHAPE),
        "channel_order": list(SURFACE_CHANNELS),
        "assets": assets,
        "sessions": all_sessions,
        "files": raw_file_entries,
        "total_decisions": total_decisions,
        "channel_valid_fraction": {
            "surface": [
                (float(aggregate_surface_valid[i]) / total_cells_per_channel)
                if total_cells_per_channel
                else 0.0
                for i in range(16)
            ],
            "context": [
                (float(aggregate_context_valid[i]) / total_context_rows)
                if total_context_rows
                else 0.0
                for i in range(12)
            ],
        },
        "surface_channels": list(SURFACE_CHANNELS),
        "invalid_reasons": aggregate_reasons,
        "notes": [
            "unnormalized per-day tensors stored once; no L-window duplication",
            "all rows are synthetic canonical fixture data",
        ],
    }
    raw_manifest_sha256 = atomic_write_json(
        raw_manifest_path, raw_descriptor, canonical=True
    )

    # Fold-only robust scaler fitted solely on training sessions.
    train_sessions = roles.get("train", [])
    train_session_set = set(train_sessions)
    accumulator = RobustScalerAccumulator(
        clip=float(surface_cfg["normalize_clip"]),
        scale_floor=float(surface_cfg["normalize_scale_floor"]),
        seed=int(raw["train"]["final_seed"]),
        max_per_group=512,
    )
    for asset_id in assets:
        for session_date in sorted(train_session_set):
            if (asset_id, session_date) not in raw_stats:
                continue
            raw_path = _raw_feature_path(config, asset_id, session_date)
            arrays = _read_npz(raw_path)
            accumulator.add_group(
                arrays["surface_values"],
                arrays["surface_mask"].astype(bool),
                arrays["context_values"],
                arrays["context_mask"].astype(bool),
            )
    scaler = accumulator.fit()
    fold_dir = _fold_feature_dir(config, fold_id, synthetic=synthetic)
    scaler_path = fold_dir / "scaler.json"
    scaler_file_hash = save_scaler(scaler_path, scaler)
    scaler_hash = scaler.scaler_hash

    normalized_entries: dict[str, dict[str, Any]] = {}
    coverage_by_asset_day: list[dict[str, Any]] = []
    role_stats: dict[str, dict[str, Any]] = {
        role: {
            "sessions": len(sessions),
            "snapshots": 0,
            "price_only_eligible": 0,
            "primary_eligible": 0,
            "coverage_sum": 0.0,
        }
        for role, sessions in roles.items()
    }
    fold_decisions = 0
    for asset_id in assets:
        for session_date in fold_sessions:
            raw_path = _raw_feature_path(config, asset_id, session_date)
            if not raw_path.is_file():
                continue
            arrays = _read_npz(raw_path)
            normalized_surface = scaler.apply_surface(
                arrays["surface_values"], arrays["surface_mask"].astype(bool)
            )
            normalized_context = scaler.apply_context(
                arrays["context_values"], arrays["context_mask"].astype(bool)
            )
            out_arrays = {
                "surface": normalized_surface,
                "surface_mask": arrays["surface_mask"].astype(bool),
                "context": normalized_context,
                "context_mask": arrays["context_mask"].astype(bool),
                "decision_ts_us": arrays["decision_ts_us"],
                "coverage": arrays["coverage"],
                "bar_valid": arrays["bar_valid"].astype(bool),
                "price_only_eligible": arrays["price_only_eligible"].astype(bool),
                "primary_eligible": arrays["primary_eligible"].astype(bool),
                "snapshot_hash": arrays["snapshot_hash"],
                "surface_hash": arrays["surface_hash"],
            }
            out_path = _fold_normalized_path(
                config, fold_id, asset_id, session_date, synthetic=synthetic
            )
            digest = _write_npz_deterministic(out_path, out_arrays)
            normalized_entries[f"{asset_id}/{session_date}"] = {
                "path": out_path.relative_to(fold_dir).as_posix(),
                "sha256": digest,
                "bytes": out_path.stat().st_size,
                "decisions": int(len(arrays["decision_ts_us"])),
            }
            stats = raw_stats[(asset_id, session_date)]
            role = role_by_session.get(session_date, "unassigned")
            entry = {
                "asset_id": asset_id,
                "session_date": session_date,
                "role": role,
                "snapshots": int(stats["snapshot_count"]),
                "bar_valid": int(stats["bar_valid_count"]),
                "price_only_eligible": int(stats["price_only_eligible_count"]),
                "primary_eligible": int(stats["primary_eligible_count"]),
                "coverage_mean": float(stats["coverage_mean"]),
                "coverage_min": float(stats["coverage_min"]),
                "coverage_max": float(stats["coverage_max"]),
                "invalid_reasons": stats["invalid_reasons"],
                "raw_file_sha256": raw_file_entries[f"{asset_id}/{session_date}"]["sha256"],
                "normalized_file_sha256": digest,
            }
            coverage_by_asset_day.append(entry)
            fold_decisions += int(stats["snapshot_count"])
            if role in role_stats:
                snapshot_count = int(stats["snapshot_count"])
                role_stats[role]["snapshots"] += snapshot_count
                role_stats[role]["price_only_eligible"] += int(
                    stats["price_only_eligible_count"]
                )
                role_stats[role]["primary_eligible"] += int(
                    stats["primary_eligible_count"]
                )
                role_stats[role]["coverage_sum"] += (
                    float(stats["coverage_mean"]) * snapshot_count
                )
    for role_info in role_stats.values():
        snapshot_count = role_info["snapshots"]
        role_info["coverage_mean"] = (
            role_info.pop("coverage_sum") / snapshot_count if snapshot_count else 0.0
        )
    if not coverage_by_asset_day:
        raise ConfigError("no fold feature files were built")
    total_snapshots = sum(item["snapshots"] for item in coverage_by_asset_day)
    total_price_only = sum(item["price_only_eligible"] for item in coverage_by_asset_day)
    total_primary = sum(item["primary_eligible"] for item in coverage_by_asset_day)
    split_manifest_path = (
        config.data_dir
        / "splits"
        / f"{fold_id}_{'synthetic' if synthetic else 'real'}"
        / "manifest.json"
    )
    split_manifest_sha256 = (
        sha256_file(split_manifest_path) if split_manifest_path.is_file() else None
    )
    feature_descriptor = {
        "fold": fold_id,
        "feature_version": SURFACE_FEATURE_VERSION,
        "synthetic": synthetic,
        "config_sha256": config.sha256,
        "raw_manifest_sha256": raw_manifest_sha256,
        "scaler_hash": scaler_hash,
        "scaler_file_sha256": scaler_file_hash,
        "split_manifest_sha256": split_manifest_sha256,
        "files": {
            key: value["sha256"] for key, value in sorted(normalized_entries.items())
        },
    }
    feature_sha256 = canonical_json_sha256(feature_descriptor)
    manifest = {
        "schema_version": "1.0",
        "feature_version": SURFACE_FEATURE_VERSION,
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "config_sha256": config.sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "split_sha256": split_manifest.get("split_sha256"),
        "raw_manifest_path": str(raw_manifest_path),
        "raw_manifest_sha256": raw_manifest_sha256,
        "scaler_path": str(scaler_path),
        "scaler_hash": scaler_hash,
        "scaler_file_sha256": scaler_file_hash,
        "scaler": {
            "clip": float(scaler.clip),
            "scale_floor": float(scaler.scale_floor),
            "seed": int(scaler.seed),
            "surface_median": [float(x) for x in scaler.surface_median],
            "surface_scale": [float(x) for x in scaler.surface_scale],
            "context_median": [float(x) for x in scaler.context_median],
            "context_scale": [float(x) for x in scaler.context_scale],
            "surface_valid_counts": [int(x) for x in scaler.surface_valid_counts],
            "context_valid_counts": [int(x) for x in scaler.context_valid_counts],
            "surface_clipped_fraction": [
                float(x) for x in scaler.surface_clipped_fraction
            ],
            "context_clipped_fraction": [
                float(x) for x in scaler.context_clipped_fraction
            ],
            "fit_sessions": sorted(train_session_set),
            "fit_session_count": len(train_session_set),
            "fit_role": "train",
        },
        "feature_sha256": feature_sha256,
        "shape": {
            "surface": [*SURFACE_SHAPE],
            "context": [12],
            "channel_order": list(SURFACE_CHANNELS),
        },
        "assets": assets,
        "fold_sessions": fold_sessions,
        "role_by_session": role_by_session,
        "role_stats": role_stats,
        "files": normalized_entries,
        "coverage_by_asset_day": coverage_by_asset_day,
        "counts": {
            "fold_sessions": len(fold_sessions),
            "fold_asset_sessions": len(coverage_by_asset_day),
            "raw_sessions": len(all_sessions),
            "raw_asset_sessions": len(raw_file_entries),
            "snapshots": total_snapshots,
            "fold_decisions": fold_decisions,
            "all_raw_decisions": total_decisions,
            "price_only_eligible": total_price_only,
            "primary_eligible": total_primary,
            "primary_eligible_fraction": (
                total_primary / total_snapshots if total_snapshots else 0.0
            ),
            "split_sample_count": split_manifest.get("sample_count"),
            "split_role_counts": split_manifest.get("role_counts"),
            "price_only_denominator": total_price_only,
        },
        "channel_valid_fraction_raw": raw_descriptor["channel_valid_fraction"],
        "invalid_reasons": aggregate_reasons,
        "normalization": {
            "method": "robust_median_iqr_clip",
            "clip": float(scaler.clip),
            "scale_floor": float(scaler.scale_floor),
            "invalid_to_zero_after_scaling": True,
            "mask_appended": True,
            "fit_only_on_train_sessions": True,
            "seed": int(scaler.seed),
        },
        "notes": [
            "all synthetic; no real data or provider calls",
            "scaler fit on train sessions only; other roles excluded from fit",
            "per-day tensors saved once; L-windows are not duplicated",
            "invalid cells are zero after scaling with mask false; no fabrication",
        ],
    }
    manifest_path = fold_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        **{key: manifest[key] for key in (
            "schema_version",
            "feature_version",
            "fold",
            "synthetic",
            "rights_scope_id",
            "config_sha256",
            "raw_manifest_sha256",
            "scaler_hash",
            "scaler_file_sha256",
            "feature_sha256",
            "counts",
            "role_stats",
            "invalid_reasons",
            "channel_valid_fraction_raw",
            "normalization",
        )},
        "status": "built",
        "manifest_path": str(manifest_path),
        "scaler_path": str(scaler_path),
        "raw_manifest_path": str(raw_manifest_path),
    }


def load_feature_manifest(
    config: LoadedConfig, *, fold_id: str = "D1", synthetic: bool = True
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data feature manifests are blocked without written rights")
    path = _fold_feature_dir(config, fold_id, synthetic=synthetic) / "manifest.json"
    if not path.is_file():
        raise ConfigError(f"feature manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ConfigError("feature manifest must be an object")
    return manifest


def audit_features(
    config: LoadedConfig, *, fold_id: str = "D1", synthetic: bool = True
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data feature audit is blocked without written rights")
    manifest = load_feature_manifest(config, fold_id=fold_id, synthetic=synthetic)
    fold_dir = _fold_feature_dir(config, fold_id, synthetic=synthetic)
    files = manifest.get("files", {})
    files_checked = 0
    files_failed: list[dict[str, Any]] = []
    for key, entry in files.items():
        if not isinstance(entry, Mapping):
            continue
        path = fold_dir / str(entry.get("path"))
        files_checked += 1
        if not path.is_file():
            files_failed.append({"file": key, "reason": "missing"})
            continue
        digest = sha256_file(path)
        if digest != entry.get("sha256"):
            files_failed.append(
                {
                    "file": key,
                    "reason": "sha256_mismatch",
                    "expected": entry.get("sha256"),
                    "actual": digest,
                }
            )
    scaler_path = Path(str(manifest.get("scaler_path")))
    scaler_verified = False
    if scaler_path.is_file():
        scaler_data = json.loads(scaler_path.read_text(encoding="utf-8"))
        scaler_verified = scaler_data.get("scaler_hash") == manifest.get("scaler_hash")
    else:
        files_failed.append({"file": "scaler.json", "reason": "missing"})
    calibration_counts = manifest.get("counts", {})
    channel_fraction = manifest.get("channel_valid_fraction_raw", {})
    report = {
        "status": "ok" if not files_failed and scaler_verified else "warning",
        "fold": fold_id,
        "feature_version": manifest.get("feature_version"),
        "synthetic": manifest.get("synthetic"),
        "rights_scope_id": manifest.get("rights_scope_id"),
        "manifest_path": str(fold_dir / "manifest.json"),
        "feature_sha256": manifest.get("feature_sha256"),
        "scaler_hash": manifest.get("scaler_hash"),
        "scaler_verified": scaler_verified,
        "files_checked": files_checked,
        "files_failed": files_failed,
        "all_hashes_ok": not files_failed,
        "counts": calibration_counts,
        "role_stats": manifest.get("role_stats", {}),
        "channel_valid_fraction_raw": channel_fraction,
        "invalid_reasons": manifest.get("invalid_reasons", {}),
        "normalization": manifest.get("normalization", {}),
        "scaler_fit_sessions": manifest.get("scaler", {}).get("fit_sessions", []),
        "no_future_in_scaler_fit": bool(
            manifest.get("normalization", {}).get("fit_only_on_train_sessions")
        ),
        "primary_coverage_threshold": float(
            config.raw["data"]["min_surface_coverage"]  # type: ignore[index]
        ),
        "shape": manifest.get("shape", {}),
        "coverage_by_asset_day_count": len(manifest.get("coverage_by_asset_day", [])),
    }
    return report


__all__ = [
    "SURFACE_FEATURE_VERSION",
    "SURFACE_SHAPE",
    "audit_features",
    "build_features",
    "load_feature_manifest",
]
