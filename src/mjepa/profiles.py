"""Asset vocabulary, frozen context embeddings and train-only state profiles (M08)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from .config import config_raw
from .data.calendar import local_session_date
from .data.ingest import canonical_store_for_config
from .data.splits import load_split_samples, write_split_samples
from .exceptions import ConfigError, RightsError
from .features.dataset import _fold_feature_dir, _write_npz_deterministic
from .features.labels import load_labels
from .provenance import atomic_write_json, canonical_json_sha256
from .types import LoadedConfig

PROFILE_VERSION = "profiles-v1"
EMBEDDING_VERSION = "frozen-feature-embed-v1"
EMBEDDING_DIM = 128
STATE_COUNT = 8
UNKNOWN_ASSET_ID = 0
IDENTITY_DROPOUT_RATE = 0.10


def frozen_feature_embedding(
    surface: np.ndarray,
    surface_mask: np.ndarray,
    context: np.ndarray,
    context_mask: np.ndarray,
) -> np.ndarray:
    """Deterministic 128-d frozen context adapter from normalized feature arrays."""

    values = np.asarray(surface, dtype=np.float64)
    mask = np.asarray(surface_mask, dtype=bool)
    ctx = np.asarray(context, dtype=np.float64)
    ctx_mask = np.asarray(context_mask, dtype=bool)
    if values.shape != (2, 16, 8, 16) or mask.shape != values.shape:
        raise ConfigError("surface/mask must have shape (2,16,8,16)")
    if ctx.shape != (12,) or ctx_mask.shape != (12,):
        raise ConfigError("context/mask must have shape (12,)")
    out = np.zeros(EMBEDDING_DIM, dtype=np.float64)
    out[0:12] = np.where(ctx_mask, ctx, 0.0)
    out[12:24] = ctx_mask.astype(np.float64)
    cursor = 24
    right_means = []
    for right in range(2):
        for channel in range(16):
            channel_values = values[right, :, :, channel]
            channel_mask = mask[right, :, :, channel]
            valid = channel_values[channel_mask]
            if valid.size:
                out[cursor] = float(np.median(valid))
                out[cursor + 1] = float(
                    np.percentile(valid, 75.0) - np.percentile(valid, 25.0)
                )
                out[cursor + 2] = float(valid.size) / float(channel_values.size)
            cursor += 3
        right_means.append(float(mask[right].mean()))
    tail = np.asarray(
        [
            float(mask.mean()),
            float(np.mean(np.where(ctx_mask, ctx, 0.0))),
            float(ctx_mask.mean()),
            right_means[0],
            right_means[1],
            float(np.std(np.where(ctx_mask, ctx, 0.0))),
            float(values[mask].mean()) if np.any(mask) else 0.0,
            1.0,
        ],
        dtype=np.float64,
    )
    out[120:128] = np.where(np.isfinite(tail), tail, 0.0)
    if not np.all(np.isfinite(out)):
        raise ConfigError("frozen embedding contains non-finite values")
    return out.astype(np.float32)


def fit_asset_vocabulary(train_assets: Sequence[str]) -> dict[str, Any]:
    """Frozen train-only asset vocabulary; UNKNOWN=0 reserved, IDs start at 1."""

    assets = sorted({str(asset) for asset in train_assets if str(asset).strip()})
    if not assets:
        raise ConfigError("asset vocabulary requires non-empty training assets")
    mapping = {asset: index + 1 for index, asset in enumerate(assets)}
    return {
        "version": "asset-vocab-v1",
        "unknown_id": UNKNOWN_ASSET_ID,
        "assets": mapping,
        "asset_count": len(mapping),
        "frozen_on": "train",
        "vocab_hash": canonical_json_sha256(
            {"version": "asset-vocab-v1", "assets": mapping}
        ),
    }


def apply_identity_dropout(
    asset_ids: Sequence[int],
    *,
    rate: float = IDENTITY_DROPOUT_RATE,
    seed: int = 42,
) -> np.ndarray:
    if not (0.0 <= rate <= 1.0):
        raise ConfigError("identity dropout rate must be in [0,1]")
    ids = np.asarray(asset_ids, dtype=np.int64)
    if np.any(ids < 0):
        raise ConfigError("asset IDs must be non-negative")
    rng = np.random.default_rng(int(seed))
    drop = rng.random(ids.shape[0]) < float(rate)
    return np.where(drop, UNKNOWN_ASSET_ID, ids).astype(np.int64)


def encode_asset_ids(asset_ids: Sequence[str], vocab: Mapping[str, Any]) -> np.ndarray:
    mapping = vocab.get("assets", {})
    if not isinstance(mapping, Mapping):
        raise ConfigError("invalid asset vocabulary")
    return np.asarray(
        [int(mapping.get(str(asset), UNKNOWN_ASSET_ID)) for asset in asset_ids],
        dtype=np.int64,
    )


def leave_one_asset_out(
    samples: Sequence[Mapping[str, Any]], excluded_asset: str
) -> list[Mapping[str, Any]]:
    """Exclude the entire asset from every fitted object (transfer diagnostic)."""

    return [sample for sample in samples if str(sample.get("asset_id")) != excluded_asset]


def fit_kmeans_states(
    train_embeddings: np.ndarray,
    *,
    k: int = STATE_COUNT,
    seed: int = 42,
) -> dict[str, Any]:
    embeddings = np.asarray(train_embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise ConfigError("train embeddings must be [N,128]")
    if embeddings.shape[0] < k:
        raise ConfigError("insufficient training embeddings for K states")
    if not np.all(np.isfinite(embeddings)):
        raise ConfigError("train embeddings contain non-finite values")
    mean = embeddings.mean(axis=0)
    std = embeddings.std(axis=0)
    scale = np.where(std > 1e-6, std, 1.0)
    standardized = (embeddings - mean) / scale
    model = KMeans(n_clusters=int(k), random_state=int(seed), n_init=3)
    labels = model.fit_predict(standardized)
    centers = np.asarray(model.cluster_centers_, dtype=np.float64)
    if not np.all(np.isfinite(centers)):
        raise ConfigError("non-finite state centroids")
    distances = np.linalg.norm(standardized - centers[labels], axis=1)
    return {
        "k": int(k),
        "seed": int(seed),
        "scaler_mean": mean,
        "scaler_scale": scale,
        "centers": centers,
        "train_labels": labels.astype(np.int64),
        "inertia": float(np.sum(distances * distances)),
        "distortion_mean": float(np.mean(distances)),
        "fit_hash": canonical_json_sha256(
            {
                "version": "states-v1",
                "embedding_version": EMBEDDING_VERSION,
                "k": int(k),
                "seed": int(seed),
                "mean": np.round(mean, 9).tolist(),
                "scale": np.round(scale, 9).tolist(),
                "centers": np.round(centers, 9).tolist(),
            }
        ),
    }


def predict_states(
    embeddings: np.ndarray, state_model: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(embeddings, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    mean = np.asarray(state_model["scaler_mean"], dtype=np.float64)
    scale = np.asarray(state_model["scaler_scale"], dtype=np.float64)
    centers = np.asarray(state_model["centers"], dtype=np.float64)
    std = (data - mean) / scale
    distances = np.linalg.norm(std[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(distances, axis=1).astype(np.int64)
    min_dist = distances[np.arange(data.shape[0]), labels]
    return labels, min_dist


def build_state_profiles(
    *,
    state_labels: np.ndarray,
    embeddings: np.ndarray,
    labels: Sequence[Mapping[str, Any]],
    train_asset_ids: Sequence[str],
    state_model: Mapping[str, Any],
    train_hash: str,
    aligned_ys: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    del embeddings
    k = int(state_model["k"])
    labels_array = np.asarray(state_labels, dtype=np.int64)
    if aligned_ys is not None:
        if len(aligned_ys) != len(labels_array):
            raise ConfigError("aligned label outcomes must match embedding rows")
        y_values = np.asarray(
            [np.nan if value is None else float(value) for value in aligned_ys],
            dtype=np.float64,
        )
    else:
        y_values = np.full(len(labels_array), np.nan, dtype=np.float64)
    state_stats: dict[str, Any] = {}
    for state in range(k):
        mask = labels_array == state
        valid_values = y_values[mask & np.isfinite(y_values)]
        state_stats[str(state)] = {
            "state_id": f"state_{state}",
            "occupancy": float(np.mean(mask)) if mask.size else 0.0,
            "train_count": int(np.sum(mask)),
            "observed_Y_H_mean": (
                float(np.mean(valid_values)) if valid_values.size else None
            ),
            "observed_Y_H_std": (
                float(np.std(valid_values)) if valid_values.size else None
            ),
            "observed_label_count": int(valid_values.size),
        }
    asset_counts: dict[str, int] = {}
    for asset in train_asset_ids:
        asset_counts[asset] = asset_counts.get(asset, 0) + 1
    return {
        "schema_version": "1.0",
        "profile_version": PROFILE_VERSION,
        "embedding_version": EMBEDDING_VERSION,
        "embedding_dim": EMBEDDING_DIM,
        "k": k,
        "fit_hash": state_model["fit_hash"],
        "train_hash": train_hash,
        "state_stats": state_stats,
        "asset_train_counts": asset_counts,
        "source_counts": {
            "training_embeddings": int(len(labels_array)),
            "training_labels": len(labels),
            "assets": len(asset_counts),
        },
        "notes": [
            "profiles are observational train statistics, not hard-coded personalities",
            "state labels are versioned; cross-version IDs are not comparable",
            "no 0-100 personality metric is invented",
        ],
    }


def profiles_dir(config: LoadedConfig, fold_id: str, *, synthetic: bool) -> Path:
    suffix = "synthetic" if synthetic else "real"
    return config.artifact_dir / f"{fold_id}_{suffix}_profiles"


def _load_split(
    config: LoadedConfig, fold_id: str, synthetic: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        return dict(loaded["manifest"]), [dict(row) for row in loaded["samples"]]
    except ConfigError:
        store = canonical_store_for_config(
            config, provider="synthetic", synthetic=True, rights_scope_id="synthetic-local"
        )
        result = write_split_samples(config, store, fold_id=fold_id, synthetic=synthetic)
        manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
        loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        return manifest, [dict(row) for row in loaded["samples"]]


def _dt_to_us(value: Any) -> int:
    from datetime import UTC, datetime

    if not isinstance(value, datetime):
        raise ConfigError("sample timestamp must be datetime")
    utc = value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    delta = utc - datetime(1970, 1, 1, tzinfo=UTC)
    return int((delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds)


def _load_embeddings_for_samples(
    config: LoadedConfig,
    fold_id: str,
    synthetic: bool,
    samples: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    feature_root = _fold_feature_dir(config, fold_id, synthetic=synthetic) / "data"
    cache: dict[Path, tuple[dict[str, np.ndarray], dict[int, int]]] = {}
    embeddings: list[np.ndarray] = []
    kept: list[dict[str, Any]] = []
    for sample in samples:
        asset = str(sample["asset_id"])
        t = sample.get("t")
        if not isinstance(t, datetime):
            raise ConfigError("sample timestamp must be datetime")
        session = local_session_date(t).isoformat()
        path = feature_root / asset / f"{session}.npz"
        if not path.is_file():
            raise ConfigError(f"feature file missing for profiles/memory: {path}")
        entry = cache.get(path)
        if entry is None:
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: np.asarray(archive[key]) for key in archive.files}
            lookup = {int(value): index for index, value in enumerate(arrays["decision_ts_us"])}
            cache[path] = (arrays, lookup)
            entry = (arrays, lookup)
        arrays, lookup = entry
        index = lookup.get(_dt_to_us(t))
        if index is None:
            continue
        embedding = frozen_feature_embedding(
            arrays["surface"][index],
            arrays["surface_mask"][index].astype(bool),
            arrays["context"][index],
            arrays["context_mask"][index].astype(bool),
        )
        embeddings.append(embedding)
        kept.append(dict(sample))
    if not embeddings:
        raise ConfigError("no embeddings generated for samples")
    return np.vstack(embeddings), kept, len(cache)


def fit_profiles(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data profiles require written rights confirmation")
    raw = config_raw(config)
    train_cfg = raw["train"]
    assert isinstance(train_cfg, Mapping)
    split_manifest, samples = _load_split(config, fold_id, synthetic)
    train_samples = [sample for sample in samples if str(sample.get("role")) == "train"]
    if not train_samples:
        raise ConfigError("no training samples for profiles")
    vocab = fit_asset_vocabulary([str(sample["asset_id"]) for sample in train_samples])
    embeddings, kept, file_count = _load_embeddings_for_samples(
        config, fold_id, synthetic, train_samples
    )
    state_model = fit_kmeans_states(
        embeddings, k=STATE_COUNT, seed=int(train_cfg["final_seed"])
    )
    train_hash = canonical_json_sha256(
        {
            "feature_version": EMBEDDING_VERSION,
            "split_sha256": split_manifest.get("split_sha256"),
            "embedding_rows": len(kept),
            "embeddings_sha256": hashlib.sha256(
                np.round(embeddings, 6).tobytes()
            ).hexdigest(),
        }
    )
    labels = load_labels(config, fold_id=fold_id, synthetic=synthetic)
    primary_horizon = int(raw["data"]["primary_horizon_steps"])
    train_labels = [
        row
        for row in labels
        if str(row.get("role")) == "train"
        and int(row.get("horizon_steps", 0)) == primary_horizon
    ]
    label_map = {
        (
            str(row["asset_id"]),
            _dt_to_us(row["decision_ts"]),
            int(row["horizon_steps"]),
        ): row
        for row in train_labels
        if row.get("decision_ts") is not None
    }
    aligned_ys: list[float | None] = []
    for sample in kept:
        row = label_map.get(
            (str(sample["asset_id"]), _dt_to_us(sample["t"]), primary_horizon)
        )
        if (
            row is not None
            and bool(row.get("valid"))
            and isinstance(row.get("Y_H"), (int, float))
            and math.isfinite(float(row["Y_H"]))
        ):
            aligned_ys.append(float(row["Y_H"]))
        else:
            aligned_ys.append(None)
    profiles = build_state_profiles(
        state_labels=state_model["train_labels"],
        embeddings=embeddings,
        labels=train_labels,
        train_asset_ids=[str(sample["asset_id"]) for sample in kept],
        state_model=state_model,
        train_hash=train_hash,
        aligned_ys=aligned_ys,
    )
    out_dir = profiles_dir(config, fold_id, synthetic=synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_model_path = out_dir / "state_model.npz"
    state_model_sha = _write_npz_deterministic(
        state_model_path,
        {
            "scaler_mean": state_model["scaler_mean"],
            "scaler_scale": state_model["scaler_scale"],
            "centers": state_model["centers"],
            "train_labels": state_model["train_labels"],
        },
    )
    manifest = {
        **profiles,
        "schema_version": "1.0",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "config_sha256": config.sha256,
        "split_sha256": split_manifest.get("split_sha256"),
        "asset_vocab": vocab,
        "identity_dropout_rate": IDENTITY_DROPOUT_RATE,
        "no_identity_baseline_supported": True,
        "leave_one_asset_out_supported": True,
        "train_sample_count": len(kept),
        "feature_file_count": file_count,
        "state_model_path": str(state_model_path),
        "state_model_sha256": state_model_sha,
        "notes": [
            "frozen train-only KMeans k=8 on 128-d synthetic feature embeddings",
            "future/evaluation rows not used in scaler or centroid fitting",
            "predictive G3 not claimed; retrieval utility evaluated separately",
        ],
    }
    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        **manifest,
        "status": "fitted",
        "manifest_path": str(manifest_path),
    }


__all__ = [
    "EMBEDDING_DIM",
    "EMBEDDING_VERSION",
    "IDENTITY_DROPOUT_RATE",
    "PROFILE_VERSION",
    "STATE_COUNT",
    "UNKNOWN_ASSET_ID",
    "apply_identity_dropout",
    "build_state_profiles",
    "encode_asset_ids",
    "fit_asset_vocabulary",
    "fit_kmeans_states",
    "fit_profiles",
    "frozen_feature_embedding",
    "leave_one_asset_out",
    "predict_states",
    "profiles_dir",
]
