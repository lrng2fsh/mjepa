"""Deterministic local quantitative baselines B0, B1 and B2 (doc 07)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from ..config import config_raw
from ..data.calendar import local_session_date
from ..data.ingest import canonical_store_for_config
from ..data.splits import load_split_samples, write_split_samples
from ..exceptions import ConfigError, RightsError
from ..features.dataset import SURFACE_FEATURE_VERSION, _fold_feature_dir
from ..features.labels import load_labels
from ..models.calibrate import (
    DEFAULT_QUANTILES,
    apply_quantile_corrections,
    fit_quantile_corrections,
)
from ..provenance import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)
from ..types import LoadedConfig

BASELINE_FEATURE_DIM = 120
FEATURE_VARIANTS: tuple[str, ...] = ("price_only", "iv_only", "no_greek", "full")
DEFAULT_MODEL_NAMES: tuple[str, ...] = (
    "B0",
    "B1_persistence",
    "B1_ewma",
    "B2_ridge",
    "B2_gbt",
)
VARIANT_MODELS = frozenset({"B2_ridge", "B2_gbt"})


@dataclass
class BaselineSample:
    asset_id: str
    decision_ts: datetime
    session_date: str
    role: str
    snapshot_hash: str
    feature_vector: np.ndarray
    label_valid: bool
    target_y: float | None
    target_r: float | None
    past_rv6_mean: float
    ewma_variance: float
    label_end_ts: datetime | None
    label_available_ts: datetime | None
    extra: dict[str, Any] = field(default_factory=dict)


def _parquet_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    result: bytes = sink.getvalue().to_pybytes()
    return result


def _write_parquet(path: Path, rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows), schema=schema)
    data = _parquet_bytes(table)
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def _surface_summary_block(
    surface: np.ndarray, surface_mask: np.ndarray
) -> np.ndarray:
    block = np.zeros(2 * 16 * 3, dtype=np.float64)
    for right_idx in range(2):
        for channel in range(16):
            values = surface[right_idx, :, :, channel]
            mask = surface_mask[right_idx, :, :, channel]
            valid = values[mask]
            base = (right_idx * 16 + channel) * 3
            if valid.size:
                block[base] = float(np.median(valid))
                block[base + 1] = float(
                    np.percentile(valid, 75.0) - np.percentile(valid, 25.0)
                )
                block[base + 2] = float(valid.size) / float(values.size)
    return block


def _feature_vector(
    context_values: np.ndarray,
    context_mask: np.ndarray,
    surface: np.ndarray,
    surface_mask: np.ndarray,
) -> np.ndarray:
    vector = np.zeros(BASELINE_FEATURE_DIM, dtype=np.float64)
    vector[0:12] = np.asarray(context_values, dtype=np.float64)
    vector[12:24] = np.asarray(context_mask, dtype=np.float64)
    vector[24:120] = _surface_summary_block(surface, surface_mask)
    if vector.shape != (BASELINE_FEATURE_DIM,) or not np.all(np.isfinite(vector)):
        raise ValueError("invalid baseline feature vector")
    return vector


def variant_feature_matrix(
    matrix: np.ndarray, variant: str
) -> np.ndarray:
    if variant not in FEATURE_VARIANTS:
        raise ConfigError(f"unknown baseline feature variant: {variant}")
    out = np.array(matrix, dtype=np.float64, copy=True)
    if variant == "full":
        return out
    if variant == "price_only":
        out[:, 24:] = 0.0
        return out
    # Surface channel indices inside summary block.
    for right_idx in range(2):
        for channel in range(16):
            base = 24 + (right_idx * 16 + channel) * 3
            if variant == "iv_only" and channel != 2:
                out[:, base : base + 3] = 0.0
            elif variant == "no_greek" and channel in {3, 4, 5, 6, 7}:
                out[:, base : base + 3] = 0.0
    return out


def _load_bars_for_past(
    store: Any, assets: Sequence[str]
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    rows = store.read_table("underlying_bars")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        asset = str(row.get("asset_id"))
        session = str(row.get("session_date"))
        grouped.setdefault((asset, session), []).append(row)
    for key in grouped:
        grouped[key].sort(key=lambda row: row["event_ts"])
    del assets
    return grouped


def _past_variance_features(
    bars: Sequence[Mapping[str, Any]],
    decision_ts: datetime,
    *,
    ewma_lambda: float = 0.94,
) -> tuple[float, float]:
    closes: list[float] = []
    for row in bars:
        event_ts = row.get("event_ts")
        available_ts = row.get("available_ts")
        if not isinstance(event_ts, datetime) or not isinstance(available_ts, datetime):
            continue
        if event_ts > decision_ts or available_ts > decision_ts:
            continue
        close = row.get("close")
        if isinstance(close, (int, float)) and not isinstance(close, bool) and float(close) > 0:
            closes.append(float(close))
    if len(closes) < 2:
        return 0.0, 0.0
    returns = [
        math.log(closes[index] / closes[index - 1])
        for index in range(1, len(closes))
    ]
    recent = returns[-6:]
    if recent:
        past_rv6_mean = sum(value * value for value in recent) / len(recent)
    else:
        past_rv6_mean = 0.0
    ewma = 0.0
    for index, value in enumerate(returns):
        if index == 0:
            ewma = value * value
        else:
            ewma = ewma_lambda * ewma + (1.0 - ewma_lambda) * value * value
    return float(past_rv6_mean), float(ewma)


def load_baseline_samples(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> tuple[list[BaselineSample], dict[str, Any]]:
    if not synthetic:
        raise RightsError("real-data baseline training requires written rights confirmation")
    raw = config_raw(config)
    data_cfg = raw["data"]
    evaluation_cfg = raw["evaluation"]
    assert isinstance(data_cfg, Mapping)
    assert isinstance(evaluation_cfg, Mapping)
    try:
        split_loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        split_manifest = split_loaded["manifest"]
    except ConfigError:
        store = canonical_store_for_config(config, provider="synthetic", synthetic=True)
        result = write_split_samples(config, store, fold_id=fold_id, synthetic=synthetic)
        import json

        split_manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    samples = split_loaded["samples"] if "split_loaded" in locals() else load_split_samples(
        config, fold_id=fold_id, synthetic=synthetic
    )["samples"]
    primary_horizon = int(data_cfg["primary_horizon_steps"])
    labels = load_labels(config, fold_id=fold_id, synthetic=synthetic)
    label_map: dict[tuple[str, datetime, int], dict[str, Any]] = {}
    for row in labels:
        ts = row.get("decision_ts")
        if isinstance(ts, datetime):
            label_map[(str(row["asset_id"]), ts, int(row["horizon_steps"]))] = row
    labels_manifest_path = config.data_dir / "labels" / f"{fold_id}_synthetic" / "manifest.json"
    label_manifest_sha = (
        sha256_file(labels_manifest_path) if labels_manifest_path.is_file() else None
    )
    feature_manifest_path = (
        _fold_feature_dir(config, fold_id, synthetic=synthetic) / "manifest.json"
    )
    feature_manifest = (
        __import__("json").loads(feature_manifest_path.read_text(encoding="utf-8"))
        if feature_manifest_path.is_file()
        else {}
    )
    feature_manifest_sha = (
        sha256_file(feature_manifest_path) if feature_manifest_path.is_file() else None
    )
    store = canonical_store_for_config(
        config,
        provider="synthetic",
        synthetic=True,
        rights_scope_id="synthetic-local",
    )
    bars_by_key = _load_bars_for_past(store, [])
    grouped_samples: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for sample in samples:
        asset = str(sample["asset_id"])
        t = sample["t"]
        if not isinstance(t, datetime):
            continue
        session = local_session_date(t).isoformat()
        grouped_samples.setdefault((asset, session), []).append(sample)
    feature_rows: dict[tuple[str, datetime], np.ndarray] = {}
    for (asset, session), group in sorted(grouped_samples.items()):
        feature_file = (
            _fold_feature_dir(config, fold_id, synthetic=synthetic)
            / "data"
            / asset
            / f"{session}.npz"
        )
        if not feature_file.is_file():
            raise ConfigError(f"feature file missing for baseline: {feature_file}")
        with np.load(feature_file, allow_pickle=False) as archive:
            decision_us = np.asarray(archive["decision_ts_us"])
            surface_values = np.asarray(archive["surface"])
            surface_mask = np.asarray(archive["surface_mask"]).astype(bool)
            context_values = np.asarray(archive["context"])
            context_mask = np.asarray(archive["context_mask"]).astype(bool)
        lookup = {int(value): index for index, value in enumerate(decision_us)}
        epoch = datetime(1970, 1, 1, tzinfo=t.tzinfo)
        for sample in group:
            t = sample["t"]
            if not isinstance(t, datetime):
                continue
            t_utc = t.astimezone(epoch.tzinfo) if t.tzinfo else t
            delta = t_utc - epoch
            t_us = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
            index = lookup.get(t_us)
            if index is None:
                continue
            vector = _feature_vector(
                context_values[index],
                context_mask[index],
                surface_values[index],
                surface_mask[index],
            )
            feature_rows[(asset, t)] = vector
    result_rows: list[BaselineSample] = []
    for sample in samples:
        asset = str(sample["asset_id"])
        t = sample["t"]
        if not isinstance(t, datetime):
            continue
        sample_vector = feature_rows.get((asset, t))
        if sample_vector is None:
            continue
        session = local_session_date(t).isoformat()
        label = label_map.get((asset, t, primary_horizon), {})
        label_valid = bool(label.get("valid", False))
        target_y = (
            float(label["Y_H"])
            if label_valid and isinstance(label.get("Y_H"), (int, float))
            else None
        )
        target_r = (
            float(label["R_H"])
            if label_valid and isinstance(label.get("R_H"), (int, float))
            else None
        )
        past_rv6, ewma_var = _past_variance_features(
            bars_by_key.get((asset, session), []), t
        )
        result_rows.append(
            BaselineSample(
                asset_id=asset,
                decision_ts=t,
                session_date=session,
                role=str(sample.get("role", "unknown")),
                snapshot_hash=str(sample.get("snapshot_hash", "")),
                feature_vector=sample_vector,
                label_valid=label_valid,
                target_y=target_y,
                target_r=target_r,
                past_rv6_mean=past_rv6,
                ewma_variance=ewma_var,
                label_end_ts=label.get("label_end_ts"),
                label_available_ts=label.get("label_available_ts"),
                extra={"label_row": label, "source_sample": dict(sample)},
            )
        )
    dataset_meta = {
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "feature_version": SURFACE_FEATURE_VERSION,
        "feature_dim": BASELINE_FEATURE_DIM,
        "feature_manifest_sha256": feature_manifest_sha,
        "feature_sha256": feature_manifest.get("feature_sha256"),
        "label_manifest_sha256": label_manifest_sha,
        "split_manifest_sha256": split_manifest.get("split_sha256"),
        "primary_horizon_steps": primary_horizon,
        "sample_count": len(result_rows),
        "valid_label_count": sum(1 for row in result_rows if row.label_valid),
        "role_counts": {
            role: sum(1 for row in result_rows if row.role == role)
            for role in sorted({row.role for row in result_rows})
        },
    }
    return result_rows, dataset_meta


def _empirical_quantiles(
    values: Sequence[float] | np.ndarray,
    *,
    taus: Sequence[float] = DEFAULT_QUANTILES,
) -> np.ndarray:
    array = np.asarray([float(v) for v in values if v is not None], dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return np.zeros(len(taus), dtype=np.float64)
    return np.asarray(
        [float(np.quantile(array, tau, method="linear")) for tau in taus],
        dtype=np.float64,
    )


def _asset_or_pooled_values(
    rows: Sequence[BaselineSample],
    asset_id: str,
    getter: Any,
    *,
    min_asset_rows: int = 200,
) -> list[float]:
    per_asset = [
        float(getter(row))
        for row in rows
        if row.asset_id == asset_id
        and row.label_valid
        and getter(row) is not None
    ]
    if len(per_asset) >= min_asset_rows:
        return per_asset
    return [
        float(getter(row))
        for row in rows
        if row.label_valid and getter(row) is not None
    ]


def _b0_predictions(
    rows: Sequence[BaselineSample],
    *,
    horizon: int,
    rv_floor: float,
    taus: Sequence[float],
) -> tuple[dict[float, np.ndarray], dict[str, Any], dict[float, np.ndarray]]:
    n = len(rows)
    predictions = {tau: np.zeros(n, dtype=np.float64) for tau in taus}
    return_predictions = {tau: np.zeros(n, dtype=np.float64) for tau in taus}
    train_rows = [row for row in rows if row.role == "train" and row.label_valid]
    params: dict[str, Any] = {}

    def y_value(row: BaselineSample) -> float | None:
        return row.target_y

    def r_value(row: BaselineSample) -> float | None:
        return row.target_r

    per_asset_quantiles: dict[str, np.ndarray] = {}
    pooled_quantiles = _empirical_quantiles(
        [float(row.target_y) for row in train_rows if row.target_y is not None], taus=taus
    )
    r_pooled_quantiles = _empirical_quantiles(
        [float(row.target_r) for row in train_rows if row.target_r is not None], taus=taus
    )
    assets = sorted({row.asset_id for row in rows})
    for asset in assets:
        values = _asset_or_pooled_values(train_rows, asset, y_value)
        per_asset_quantiles[asset] = (
            _empirical_quantiles(values, taus=taus)
            if values
            else pooled_quantiles
        )
        r_values = _asset_or_pooled_values(train_rows, asset, r_value)
        r_quantiles = (
            _empirical_quantiles(r_values, taus=taus)
            if r_values
            else r_pooled_quantiles
        )
        for index, row in enumerate(rows):
            if row.asset_id != asset:
                continue
            for tau_index, tau in enumerate(taus):
                predictions[tau][index] = per_asset_quantiles[asset][tau_index]
                return_predictions[tau][index] = r_quantiles[tau_index]
    params["per_asset_train_quantiles"] = {
        asset: [float(x) for x in values] for asset, values in per_asset_quantiles.items()
    }
    params["pooled_train_quantiles"] = [float(x) for x in pooled_quantiles]
    params["rv_floor"] = rv_floor
    return predictions, params, return_predictions


def _b1_predictions(
    rows: Sequence[BaselineSample],
    *,
    horizon: int,
    rv_floor: float,
    taus: Sequence[float],
    mode: str,
) -> tuple[dict[float, np.ndarray], dict[str, Any], dict[float, np.ndarray]]:
    n = len(rows)
    train_rows = [row for row in rows if row.role == "train" and row.label_valid]
    centers = np.zeros(n, dtype=np.float64)
    for index, row in enumerate(rows):
        variance = row.past_rv6_mean if mode == "persistence" else row.ewma_variance
        expected = max(float(horizon) * float(variance), rv_floor)
        centers[index] = math.log(expected)
    residuals_per_asset: dict[str, list[float]] = {}
    for asset in sorted({row.asset_id for row in rows}):
        residuals: list[float] = []
        for index, row in enumerate(rows):
            if row.role != "train" or not row.label_valid or row.asset_id != asset:
                continue
            if row.target_y is None:
                continue
            residuals.append(float(row.target_y) - float(centers[index]))
        if len(residuals) < 200:
            residuals = [
                float(row.target_y) - float(centers[index])
                for index, row in enumerate(rows)
                if row.role == "train" and row.label_valid and row.target_y is not None
            ]
        residuals_per_asset[asset] = residuals
    predictions = {tau: np.zeros(n, dtype=np.float64) for tau in taus}
    for index, row in enumerate(rows):
        residuals = residuals_per_asset.get(row.asset_id, [])
        q = _empirical_quantiles(residuals, taus=taus)
        for tau_index, tau in enumerate(taus):
            predictions[tau][index] = float(centers[index] + q[tau_index])
    # Naive empirical return quantiles from training rows.
    return_predictions: dict[float, np.ndarray] = {
        tau: np.zeros(n, dtype=np.float64) for tau in taus
    }
    r_pooled = _empirical_quantiles(
        [float(row.target_r) for row in train_rows if row.target_r is not None], taus=taus
    )
    for asset in sorted({row.asset_id for row in rows}):
        values = _asset_or_pooled_values(train_rows, asset, lambda row: row.target_r)
        rq = _empirical_quantiles(values, taus=taus) if values else r_pooled
        for index, row in enumerate(rows):
            if row.asset_id == asset:
                for tau_index, tau in enumerate(taus):
                    return_predictions[tau][index] = rq[tau_index]
    params = {
        "mode": mode,
        "ewma_lambda": 0.94,
        "rv_floor": rv_floor,
        "residual_quantiles": {
            asset: [float(x) for x in _empirical_quantiles(values, taus=taus)]
            for asset, values in residuals_per_asset.items()
        },
    }
    return predictions, params, return_predictions


def _b2_ridge_predictions(
    rows: Sequence[BaselineSample],
    *,
    variant: str,
    taus: Sequence[float],
) -> tuple[dict[float, np.ndarray], dict[str, Any], dict[float, np.ndarray]]:
    n = len(rows)
    X = (
        np.vstack([row.feature_vector for row in rows])
        if n
        else np.zeros((0, BASELINE_FEATURE_DIM))
    )
    X = variant_feature_matrix(X, variant)
    train_indices = [
        index
        for index, row in enumerate(rows)
        if row.role == "train" and row.label_valid and row.target_y is not None
    ]
    predictions = {tau: np.zeros(n, dtype=np.float64) for tau in taus}
    return_predictions = {tau: np.zeros(n, dtype=np.float64) for tau in taus}
    if not train_indices:
        return predictions, {"fallback": "no_train_rows", "variant": variant}, return_predictions
    y = np.asarray(
        [float(cast(float, rows[index].target_y)) for index in train_indices],
        dtype=np.float64,
    )
    model = Ridge(alpha=1.0, fit_intercept=True)
    model.fit(X[train_indices], y)
    point = np.asarray(model.predict(X), dtype=np.float64)
    train_point = point[train_indices]
    residuals = y - train_point
    residual_quantiles = _empirical_quantiles(residuals, taus=taus)
    for tau_index, tau in enumerate(taus):
        predictions[tau] = point + residual_quantiles[tau_index]
    train_r_values = [
        float(cast(float, rows[index].target_r))
        for index in train_indices
        if rows[index].target_r is not None
    ]
    r_quantiles = _empirical_quantiles(train_r_values, taus=taus)
    for tau in taus:
        return_predictions[tau] = np.full(n, np.nan)
    for tau_index, tau in enumerate(taus):
        return_predictions[tau] = np.full(n, r_quantiles[tau_index])
    params = {
        "variant": variant,
        "alpha": 1.0,
        "feature_dim": BASELINE_FEATURE_DIM,
        "train_rows": len(train_indices),
        "residual_quantiles": [float(x) for x in residual_quantiles],
    }
    return predictions, params, return_predictions


def _b2_gbt_predictions(
    rows: Sequence[BaselineSample],
    *,
    variant: str,
    taus: Sequence[float],
    seed: int,
) -> tuple[dict[float, np.ndarray], dict[str, Any], dict[float, np.ndarray]]:
    n = len(rows)
    X = (
        np.vstack([row.feature_vector for row in rows])
        if n
        else np.zeros((0, BASELINE_FEATURE_DIM))
    )
    X = variant_feature_matrix(X, variant)
    train_indices = [
        index
        for index, row in enumerate(rows)
        if row.role == "train" and row.label_valid and row.target_y is not None
    ]
    predictions = {tau: np.zeros(n, dtype=np.float64) for tau in taus}
    return_predictions = {tau: np.zeros(n, dtype=np.float64) for tau in taus}
    if len(train_indices) < 2:
        b0_pred, _, r_pred = _b0_predictions(
            rows, horizon=6, rv_floor=1e-12, taus=taus
        )
        return b0_pred, {"fallback": "insufficient_rows", "variant": variant}, r_pred
    y = np.asarray(
        [float(cast(float, rows[index].target_y)) for index in train_indices],
        dtype=np.float64,
    )
    raw: dict[float, np.ndarray] = {}
    for tau in taus:
        model = GradientBoostingRegressor(
            loss="quantile",
            alpha=float(tau),
            n_estimators=20,
            max_depth=2,
            learning_rate=0.05,
            random_state=int(seed),
        )
        model.fit(X[train_indices], y)
        raw[tau] = np.asarray(model.predict(X), dtype=np.float64)
    stack = np.sort(np.vstack([raw[tau] for tau in taus]), axis=0)
    for tau_index, tau in enumerate(taus):
        predictions[tau] = stack[tau_index]
    train_r_values = [
        float(cast(float, rows[index].target_r))
        for index in train_indices
        if rows[index].target_r is not None
    ]
    r_quantiles = _empirical_quantiles(train_r_values, taus=taus)
    for tau_index, tau in enumerate(taus):
        return_predictions[tau] = np.full(n, r_quantiles[tau_index])
    params = {
        "variant": variant,
        "n_estimators": 20,
        "max_depth": 2,
        "learning_rate": 0.05,
        "random_state": int(seed),
        "feature_dim": BASELINE_FEATURE_DIM,
        "train_rows": len(train_indices),
    }
    return predictions, params, return_predictions


PREDICTION_SCHEMA = pa.schema(
    [
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("variant", pa.string(), nullable=False),
        pa.field("fold", pa.string(), nullable=False),
        pa.field("asset_id", pa.string(), nullable=False),
        pa.field("decision_ts", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("session_date", pa.string(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
        pa.field("horizon_steps", pa.int32(), nullable=False),
        pa.field("q10", pa.float64(), nullable=False),
        pa.field("q50", pa.float64(), nullable=False),
        pa.field("q90", pa.float64(), nullable=False),
        pa.field("q10_raw", pa.float64(), nullable=False),
        pa.field("q50_raw", pa.float64(), nullable=False),
        pa.field("q90_raw", pa.float64(), nullable=False),
        pa.field("r_q10", pa.float64(), nullable=False),
        pa.field("r_q50", pa.float64(), nullable=False),
        pa.field("r_q90", pa.float64(), nullable=False),
        pa.field("calibration_status", pa.string(), nullable=False),
        pa.field("forecast_id", pa.string(), nullable=False),
        pa.field("synthetic", pa.bool_(), nullable=False),
        pa.field("rights_scope_id", pa.string(), nullable=False),
    ],
    metadata={
        b"mjepa.schema_version": b"1.0",
        b"mjepa.table": b"baseline_predictions",
    },
)


def _write_model_predictions(
    *,
    config: LoadedConfig,
    fold_id: str,
    model_id: str,
    variant: str,
    rows: Sequence[BaselineSample],
    predictions: dict[float, np.ndarray],
    raw_predictions: dict[float, np.ndarray],
    return_predictions: dict[float, np.ndarray],
    corrections: Mapping[str, Any],
    calibrated: bool,
    model_params: Mapping[str, Any],
    dataset_meta: Mapping[str, Any],
    horizon: int,
    taus: Sequence[float],
) -> dict[str, Any]:
    root = config.artifact_dir / f"{fold_id}_baseline_synthetic" / "models" / model_id / variant
    prediction_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        forecast_id = (
            f"{model_id}:{variant}:{fold_id}:{row.asset_id}:"
            f"{row.decision_ts.isoformat()}:H{horizon}"
        )
        prediction_rows.append(
            {
                "model_id": model_id,
                "variant": variant,
                "fold": fold_id,
                "asset_id": row.asset_id,
                "decision_ts": row.decision_ts,
                "session_date": row.session_date,
                "role": row.role,
                "horizon_steps": int(horizon),
                "q10": float(predictions[taus[0]][index]),
                "q50": float(predictions[taus[1]][index]),
                "q90": float(predictions[taus[2]][index]),
                "q10_raw": float(raw_predictions[taus[0]][index]),
                "q50_raw": float(raw_predictions[taus[1]][index]),
                "q90_raw": float(raw_predictions[taus[2]][index]),
                "r_q10": float(return_predictions[taus[0]][index]),
                "r_q50": float(return_predictions[taus[1]][index]),
                "r_q90": float(return_predictions[taus[2]][index]),
                "calibration_status": "calibrated" if calibrated else "uncalibrated",
                "forecast_id": forecast_id,
                "synthetic": True,
                "rights_scope_id": "synthetic-local",
            }
        )
    prediction_rows.sort(
        key=lambda item: (
            item["asset_id"],
            item["decision_ts"],
            item["role"],
        )
    )
    prediction_path = root / "predictions.parquet"
    prediction_sha = _write_parquet(prediction_path, prediction_rows, PREDICTION_SCHEMA)
    descriptor = {
        "model_id": model_id,
        "variant": variant,
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "horizon_steps": int(horizon),
        "quantiles": [float(tau) for tau in taus],
        "feature_version": SURFACE_FEATURE_VERSION,
        "feature_dim": BASELINE_FEATURE_DIM,
        "dataset": dict(dataset_meta),
        "model_params": dict(model_params),
        "calibration": {
            "calibrated": bool(calibrated),
            "corrections": dict(corrections.get("corrections", {})),
            "rows": int(corrections.get("rows", 0)),
            "reason": corrections.get("reason"),
        },
        "prediction_file": prediction_path.name,
        "prediction_sha256": prediction_sha,
        "prediction_rows": len(prediction_rows),
    }
    model_hash = canonical_json_sha256(descriptor)
    manifest = {
        **descriptor,
        "model_hash": model_hash,
        "prediction_path": str(prediction_path),
        "notes": [
            "immutable predictions written before any offline label join",
            "no future actuals included in prediction file",
            "deterministic seed/config; calibration on calibration role only",
        ],
    }
    manifest_path = root / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        "model_id": model_id,
        "variant": variant,
        "prediction_rows": len(prediction_rows),
        "prediction_sha256": prediction_sha,
        "model_hash": model_hash,
        "manifest_path": str(manifest_path),
        "prediction_path": str(prediction_path),
        "calibrated": bool(calibrated),
        "calibration_rows": int(corrections.get("rows", 0)),
        "train_rows": int(
            sum(1 for row in rows if row.role == "train" and row.label_valid)
        ),
    }


def train_baselines(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    models: str = "all",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data baseline training requires written rights confirmation")
    raw = config_raw(config)
    data_cfg = raw["data"]
    train_cfg = raw["train"]
    evaluation_cfg = raw["evaluation"]
    assert isinstance(data_cfg, Mapping)
    assert isinstance(train_cfg, Mapping)
    assert isinstance(evaluation_cfg, Mapping)
    horizon = int(data_cfg["primary_horizon_steps"])
    rv_floor = float(evaluation_cfg["rv_floor"])
    seed = int(train_cfg["final_seed"])
    taus = DEFAULT_QUANTILES
    rows, dataset_meta = load_baseline_samples(config, fold_id=fold_id, synthetic=synthetic)
    baseline_root = config.artifact_dir / f"{fold_id}_baseline_synthetic"
    baseline_root.mkdir(parents=True, exist_ok=True)
    sample_manifest_rows = [
        {
            "asset_id": row.asset_id,
            "decision_ts": row.decision_ts,
            "session_date": row.session_date,
            "role": row.role,
            "snapshot_hash": row.snapshot_hash,
            "label_valid": row.label_valid,
            "Y_H": row.target_y,
            "R_H": row.target_r,
            "label_end_ts": row.label_end_ts,
            "label_available_ts": row.label_available_ts,
        }
        for row in rows
    ]
    sample_schema = pa.schema(
        [
            pa.field("asset_id", pa.string(), nullable=False),
            pa.field("decision_ts", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("session_date", pa.string(), nullable=False),
            pa.field("role", pa.string(), nullable=False),
            pa.field("snapshot_hash", pa.string(), nullable=False),
            pa.field("label_valid", pa.bool_(), nullable=False),
            pa.field("Y_H", pa.float64(), nullable=True),
            pa.field("R_H", pa.float64(), nullable=True),
            pa.field("label_end_ts", pa.timestamp("us", tz="UTC"), nullable=True),
            pa.field("label_available_ts", pa.timestamp("us", tz="UTC"), nullable=True),
        ],
        metadata={b"mjepa.schema_version": b"1.0", b"mjepa.table": b"baseline_sample_rows"},
    )
    sample_path = baseline_root / "sample_rows.parquet"
    sample_sha = _write_parquet(sample_path, sample_manifest_rows, sample_schema)
    dataset_meta = {**dataset_meta, "sample_rows_sha256": sample_sha}
    requested = (
        list(DEFAULT_MODEL_NAMES)
        if models.strip().lower() == "all"
        else [name.strip() for name in models.split(",") if name.strip()]
    )
    results: list[dict[str, Any]] = []
    for model_id in requested:
        if model_id not in DEFAULT_MODEL_NAMES:
            raise ConfigError(f"unknown baseline model: {model_id}")
        variants = FEATURE_VARIANTS if model_id in VARIANT_MODELS else ("all",)
        for variant in variants:
            if model_id == "B0":
                raw_pred, params, r_pred = _b0_predictions(
                    rows, horizon=horizon, rv_floor=rv_floor, taus=taus
                )
            elif model_id in {"B1_persistence", "B1_ewma"}:
                raw_pred, params, r_pred = _b1_predictions(
                    rows,
                    horizon=horizon,
                    rv_floor=rv_floor,
                    taus=taus,
                    mode="persistence" if model_id == "B1_persistence" else "ewma",
                )
            elif model_id == "B2_ridge":
                raw_pred, params, r_pred = _b2_ridge_predictions(
                    rows, variant=variant, taus=taus
                )
            else:
                raw_pred, params, r_pred = _b2_gbt_predictions(
                    rows, variant=variant, taus=taus, seed=seed
                )
            calibration_rows = [
                index
                for index, row in enumerate(rows)
                if row.role == "calibration"
                and row.label_valid
                and row.target_y is not None
            ]
            if calibration_rows:
                y_cal = [
                    float(cast(float, rows[index].target_y))
                    for index in calibration_rows
                ]
                raw_cal = {
                    tau: [float(raw_pred[tau][index]) for index in calibration_rows]
                    for tau in taus
                }
                corrections = fit_quantile_corrections(
                    y_cal, raw_cal, quantiles=taus
                )
                calibrated = bool(corrections["calibrated"])
            else:
                corrections = {
                    "calibrated": False,
                    "reason": "no_calibration_rows",
                    "rows": 0,
                    "corrections": {str(tau): 0.0 for tau in taus},
                }
                calibrated = False
            final_pred = apply_quantile_corrections(
                raw_pred,
                corrections["corrections"],
                quantiles=taus,
            )
            for index in range(len(rows)):
                if not all(math.isfinite(float(final_pred[tau][index])) for tau in taus):
                    raise ConfigError("non-finite baseline prediction")
            result = _write_model_predictions(
                config=config,
                fold_id=fold_id,
                model_id=model_id,
                variant=variant,
                rows=rows,
                predictions=final_pred,
                raw_predictions=raw_pred,
                return_predictions=r_pred,
                corrections=corrections,
                calibrated=calibrated,
                model_params=params,
                dataset_meta=dataset_meta,
                horizon=horizon,
                taus=taus,
            )
            results.append(result)
    manifest = {
        "schema_version": "1.0",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "models_requested": requested,
        "model_results": results,
        "dataset": dataset_meta,
        "sample_rows_path": str(sample_path),
        "sample_rows_sha256": sample_sha,
        "notes": [
            "B0/B1/B2 baselines only; B3 neural model is M06",
            "all fit on train roles; calibration corrections fit only on calibration role",
            "evaluation role never used for fitting or calibration",
        ],
    }
    manifest_path = baseline_root / "train_manifest.json"
    manifest_sha = atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        "status": "trained",
        "fold": fold_id,
        "synthetic": True,
        "baseline_root": str(baseline_root),
        "train_manifest_path": str(manifest_path),
        "train_manifest_sha256": manifest_sha,
        "sample_rows_sha256": sample_sha,
        "model_count": len(results),
        "models": results,
        "dataset": dataset_meta,
    }


__all__ = [
    "BASELINE_FEATURE_DIM",
    "DEFAULT_MODEL_NAMES",
    "FEATURE_VARIANTS",
    "PREDICTION_SCHEMA",
    "BaselineSample",
    "load_baseline_samples",
    "train_baselines",
    "variant_feature_matrix",
]
