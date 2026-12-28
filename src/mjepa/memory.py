"""Train-only state transitions and as-of historical memory search (M08)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import config_raw
from .data.calendar import local_session_date
from .data.ingest import canonical_store_for_config
from .data.splits import load_split_samples, write_split_samples
from .exceptions import ConfigError, RightsError
from .features.dataset import _fold_feature_dir, _write_npz_deterministic
from .features.labels import load_labels
from .profiles import (
    EMBEDDING_DIM,
    EMBEDDING_VERSION,
    PROFILE_VERSION,
    _dt_to_us,
    _load_embeddings_for_samples,
    frozen_feature_embedding,
    predict_states,
    profiles_dir,
)
from .provenance import atomic_write_json, sha256_file
from .types import LoadedConfig

MEMORY_VERSION = "memory-v1"


def build_transition_matrix(
    state_sequences: Sequence[Sequence[int]],
    *,
    k: int = 8,
    alpha: float = 1.0,
) -> dict[str, Any]:
    if k < 1 or alpha <= 0.0 or not math.isfinite(alpha):
        raise ConfigError("k and Laplace alpha must be positive")
    counts = np.zeros((k, k), dtype=np.float64)
    for sequence in state_sequences:
        states = [int(value) for value in sequence]
        if any(value < 0 or value >= k for value in states):
            raise ConfigError("state id out of range")
        for previous, following in zip(states, states[1:], strict=False):
            counts[previous, following] += 1.0
    probabilities = (counts + float(alpha)) / (
        counts.sum(axis=1, keepdims=True) + float(alpha) * k
    )
    row_sums = probabilities.sum(axis=1)
    if not np.allclose(row_sums, 1.0) or not np.all(np.isfinite(probabilities)):
        raise ConfigError("invalid transition probabilities")
    occupancies = np.zeros(k, dtype=np.float64)
    total = sum(len(sequence) for sequence in state_sequences)
    if total:
        for sequence in state_sequences:
            for state in sequence:
                occupancies[int(state)] += 1.0
        occupancies /= float(total)
    return {
        "k": int(k),
        "alpha": float(alpha),
        "counts": counts.astype(np.int64).tolist(),
        "probabilities": probabilities.astype(np.float64).tolist(),
        "occupancy": occupancies.astype(np.float64).tolist(),
        "total_transitions": int(counts.sum()),
        "state_occupancy": {str(i): float(occupancies[i]) for i in range(k)},
    }


def transition_predict(probabilities: np.ndarray, state_id: int) -> dict[str, float]:
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ConfigError("transition matrix must be square")
    if state_id < 0 or state_id >= matrix.shape[0]:
        raise ConfigError("state id out of range")
    return {str(index): float(value) for index, value in enumerate(matrix[state_id])}


def historical_neighbor_query(
    index_records: Sequence[Mapping[str, Any]],
    query_embedding: np.ndarray,
    *,
    query_asset_id: str,
    query_decision_us: int,
    query_session_date: str,
    as_of_us: int,
    k: int = 20,
    exclude_same_day: bool = True,
) -> dict[str, Any]:
    """Honest as-of cosine search; future/unavailable/overlapping records excluded."""

    if k < 1:
        raise ConfigError("k must be positive")
    query = np.asarray(query_embedding, dtype=np.float64).reshape(-1)
    if query.shape != (EMBEDDING_DIM,) or not np.all(np.isfinite(query)):
        raise ConfigError("invalid query embedding")
    q_norm = float(np.linalg.norm(query))
    eligible: list[dict[str, Any]] = []
    for record in index_records:
        asset = str(record["asset_id"])
        decision_us = int(record["decision_us"])
        label_end_us = int(record["label_end_us"])
        label_available_us = int(record["label_available_us"])
        session = str(record["session_date"])
        if label_available_us > as_of_us or label_end_us > as_of_us:
            continue
        if decision_us >= as_of_us:
            continue
        if asset == query_asset_id and (
            decision_us == query_decision_us
            or (
                decision_us <= query_decision_us
                and label_end_us >= query_decision_us
            )
        ):
            continue
        if exclude_same_day and asset == query_asset_id and session == query_session_date:
            continue
        embedding = np.asarray(record["embedding"], dtype=np.float64).reshape(-1)
        if embedding.shape != (EMBEDDING_DIM,) or not np.all(np.isfinite(embedding)):
            continue
        norm = float(np.linalg.norm(embedding))
        denominator = q_norm * norm
        similarity = float(np.dot(query, embedding) / denominator) if denominator > 0.0 else 0.0
        if not math.isfinite(similarity):
            similarity = 0.0
        eligible.append(
            {
                "asset_id": asset,
                "decision_us": decision_us,
                "decision_ts": datetime.fromtimestamp(
                    decision_us / 1_000_000, tz=UTC
                ).isoformat(),
                "session_date": session,
                "similarity": float(similarity),
                "state_id": int(record.get("state_id", -1)),
                "observed_Y_H": float(record["Y_H"]),
                "observed_R_H": float(record["R_H"]),
                "label_end_ts": datetime.fromtimestamp(
                    label_end_us / 1_000_000, tz=UTC
                ).isoformat(),
                "label_available_ts": datetime.fromtimestamp(
                    label_available_us / 1_000_000, tz=UTC
                ).isoformat(),
            }
        )
    eligible.sort(
        key=lambda item: (
            -item["similarity"],
            item["decision_us"],
            item["asset_id"],
        )
    )
    if not eligible:
        return {
            "status": "unavailable",
            "reason": "no_eligible_matured_neighbors",
            "neighbors": [],
            "cohort_count": 0,
            "excluded_future_or_unavailable": True,
        }
    return {
        "status": "ok",
        "reason": None,
        "neighbors": eligible[:k],
        "cohort_count": len(eligible),
        "excluded_future_or_unavailable": True,
    }


def memory_dir(config: LoadedConfig, fold_id: str, *, synthetic: bool) -> Path:
    suffix = "synthetic" if synthetic else "real"
    return config.artifact_dir / f"{fold_id}_{suffix}_memory"


def _load_profile_state_model(
    config: LoadedConfig, fold_id: str, synthetic: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    pdir = profiles_dir(config, fold_id, synthetic=synthetic)
    manifest_path = pdir / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigError(
            f"profiles manifest missing: {manifest_path}; run `profiles fit` first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(pdir / "state_model.npz", allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    state_model = {
        "k": int(manifest["k"]),
        "fit_hash": manifest["fit_hash"],
        "scaler_mean": arrays["scaler_mean"],
        "scaler_scale": arrays["scaler_scale"],
        "centers": arrays["centers"],
        "train_labels": arrays["train_labels"],
    }
    return manifest, state_model, arrays


def build_memory_index(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
    k_states: int = 8,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data memory requires written rights confirmation")
    raw = config_raw(config)
    data_cfg = raw["data"]
    assert isinstance(data_cfg, Mapping)
    profile_manifest, state_model, _ = _load_profile_state_model(
        config, fold_id, synthetic
    )
    try:
        split_loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        split_manifest = dict(split_loaded["manifest"])
        samples = [dict(row) for row in split_loaded["samples"]]
    except ConfigError:
        store = canonical_store_for_config(
            config, provider="synthetic", synthetic=True, rights_scope_id="synthetic-local"
        )
        result = write_split_samples(config, store, fold_id=fold_id, synthetic=synthetic)
        split_manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
        split_loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        samples = [dict(row) for row in split_loaded["samples"]]
    train_samples = [sample for sample in samples if str(sample.get("role")) == "train"]
    embeddings, kept, _ = _load_embeddings_for_samples(
        config, fold_id, synthetic, train_samples
    )
    states, distances = predict_states(embeddings, state_model)
    ood_threshold = float(np.quantile(distances, 0.99, method="linear")) if distances.size else 0.0
    horizon = int(data_cfg["primary_horizon_steps"])
    labels = load_labels(config, fold_id=fold_id, synthetic=synthetic)
    label_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in labels:
        ts = row.get("decision_ts")
        if isinstance(ts, datetime):
            label_map[(str(row["asset_id"]), _dt_to_us(ts), int(row["horizon_steps"]))] = row
    records: list[dict[str, Any]] = []
    sequences_by_key: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for sample, embedding, state_id in zip(kept, embeddings, states, strict=True):
        asset = str(sample["asset_id"])
        decision_us = _dt_to_us(sample["t"])
        session = local_session_date(sample["t"]).isoformat()
        label = label_map.get((asset, decision_us, horizon))
        if label is None or not bool(label.get("valid")):
            continue
        if (
            label.get("Y_H") is None
            or label.get("R_H") is None
            or not isinstance(label.get("label_end_ts"), datetime)
            or not isinstance(label.get("label_available_ts"), datetime)
        ):
            continue
        Y_H = float(label["Y_H"])
        R_H = float(label["R_H"])
        if not (math.isfinite(Y_H) and math.isfinite(R_H)):
            continue
        record = {
            "asset_id": asset,
            "decision_us": decision_us,
            "session_date": session,
            "state_id": int(state_id),
            "embedding": embedding,
            "Y_H": Y_H,
            "R_H": R_H,
            "label_end_us": _dt_to_us(label["label_end_ts"]),
            "label_available_us": _dt_to_us(label["label_available_ts"]),
        }
        records.append(record)
        sequences_by_key.setdefault((asset, session), []).append(
            (decision_us, int(state_id))
        )
    if not records:
        raise ConfigError("no matured training memory records")
    state_sequences = [
        [state for _, state in sorted(entries, key=lambda item: item[0])]
        for _, entries in sorted(sequences_by_key.items())
    ]
    transitions = build_transition_matrix(state_sequences, k=k_states, alpha=1.0)
    transitions["state_sequences_count"] = len(state_sequences)
    out_dir = memory_dir(config, fold_id, synthetic=synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_values = np.asarray([record["asset_id"] for record in records], dtype="<U16")
    embeddings_array = np.vstack([record["embedding"] for record in records]).astype(np.float32)
    arrays = {
        "asset_id": asset_values,
        "decision_us": np.asarray([record["decision_us"] for record in records], dtype=np.int64),
        "session_date": np.asarray([record["session_date"] for record in records], dtype="<U16"),
        "state_id": np.asarray([record["state_id"] for record in records], dtype=np.int64),
        "label_end_us": np.asarray([record["label_end_us"] for record in records], dtype=np.int64),
        "label_available_us": np.asarray(
            [record["label_available_us"] for record in records], dtype=np.int64
        ),
        "Y_H": np.asarray([record["Y_H"] for record in records], dtype=np.float64),
        "R_H": np.asarray([record["R_H"] for record in records], dtype=np.float64),
        "embeddings": embeddings_array,
        "transitions": np.asarray(transitions["probabilities"], dtype=np.float64),
    }
    index_path = out_dir / "memory_index.npz"
    index_sha = _write_npz_deterministic(index_path, arrays)
    manifest = {
        "schema_version": "1.0",
        "memory_version": MEMORY_VERSION,
        "profile_version": profile_manifest.get("profile_version", PROFILE_VERSION),
        "embedding_version": EMBEDDING_VERSION,
        "state_model_fit_hash": profile_manifest.get("fit_hash"),
        "model_hash": state_model["fit_hash"],
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "config_sha256": config.sha256,
        "split_sha256": split_manifest.get("split_sha256"),
        "index_path": str(index_path),
        "index_sha256": index_sha,
        "record_count": len(records),
        "asset_counts": {
            asset: sum(1 for record in records if record["asset_id"] == asset)
            for asset in sorted({record["asset_id"] for record in records})
        },
        "primary_horizon_steps": horizon,
        "ood_threshold": ood_threshold,
        "state_k": int(k_states),
        "transitions": transitions,
        "versions": {
            "memory": MEMORY_VERSION,
            "profiles": PROFILE_VERSION,
            "embedding": EMBEDDING_VERSION,
            "states": f"states-v1:{profile_manifest.get('fit_hash')}",
        },
        "index_includes": "train-role matured records only; no evaluation or sealed F",
        "notes": [
            "search restricts to matured outcomes available at query as_of",
            "historical neighbors are observed outcomes, not forecasts or alpha evidence",
            "embeddings are synthetic-local; no external upload or raw records",
        ],
    }
    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        **manifest,
        "status": "built",
        "manifest_path": str(manifest_path),
    }


def _load_memory_records(
    config: LoadedConfig, fold_id: str, synthetic: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    mdir = memory_dir(config, fold_id, synthetic=synthetic)
    manifest_path = mdir / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigError(f"memory manifest missing: {manifest_path}; run `memory build` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index_path = mdir / "memory_index.npz"
    if not index_path.is_file():
        raise ConfigError(f"memory index missing: {index_path}")
    if sha256_file(index_path) != manifest.get("index_sha256"):
        raise ConfigError("memory index hash mismatch")
    with np.load(index_path, allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    records: list[dict[str, Any]] = []
    for index in range(int(arrays["asset_id"].shape[0])):
        records.append(
            {
                "asset_id": str(arrays["asset_id"][index]),
                "decision_us": int(arrays["decision_us"][index]),
                "session_date": str(arrays["session_date"][index]),
                "state_id": int(arrays["state_id"][index]),
                "embedding": np.asarray(arrays["embeddings"][index], dtype=np.float64),
                "Y_H": float(arrays["Y_H"][index]),
                "R_H": float(arrays["R_H"][index]),
                "label_end_us": int(arrays["label_end_us"][index]),
                "label_available_us": int(arrays["label_available_us"][index]),
            }
        )
    return manifest, records


def query_memory(
    config: LoadedConfig,
    *,
    asset_id: str,
    as_of: str,
    fold_id: str = "D1",
    synthetic: bool = True,
    k: int = 20,
    exclude_same_day: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data memory query requires written rights confirmation")
    try:
        parsed = datetime.fromisoformat(str(as_of).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ConfigError(f"invalid as_of timestamp: {as_of}") from exc
    if parsed.tzinfo is None:
        raise ConfigError("as_of must include timezone")
    as_of_utc = parsed.astimezone(UTC)
    as_of_us = _dt_to_us(as_of_utc)
    manifest, records = _load_memory_records(config, fold_id, synthetic)
    profile_manifest, state_model, _ = _load_profile_state_model(
        config, fold_id, synthetic
    )
    vocab = profile_manifest.get("asset_vocab", {})
    assets_map = vocab.get("assets", {}) if isinstance(vocab, Mapping) else {}
    known_assets = assets_map if isinstance(assets_map, Mapping) else {}
    if asset_id not in known_assets:
        return {
            "schema_version": "1.0",
            "status": "unavailable",
            "reason": "unknown_asset",
            "asset_id": asset_id,
            "as_of": as_of_utc.isoformat(),
            "neighbors": [],
            "cohort_count": 0,
            "rights_scope_id": "synthetic-local",
            "synthetic": True,
            "memory_version": MEMORY_VERSION,
        }
    session = local_session_date(as_of_utc).isoformat()
    feature_path = (
        _fold_feature_dir(config, fold_id, synthetic=synthetic)
        / "data"
        / asset_id
        / f"{session}.npz"
    )
    query_embedding: np.ndarray | None = None
    query_decision_us = as_of_us
    if feature_path.is_file():
        with np.load(feature_path, allow_pickle=False) as archive:
            decision_us = np.asarray(archive["decision_ts_us"], dtype=np.int64)
        matches = np.flatnonzero(decision_us == as_of_us)
        if matches.size:
            with np.load(feature_path, allow_pickle=False) as archive:
                idx = int(matches[0])
                query_embedding = frozen_feature_embedding(
                    archive["surface"][idx],
                    archive["surface_mask"][idx].astype(bool),
                    archive["context"][idx],
                    archive["context_mask"][idx].astype(bool),
                )
    if query_embedding is None:
        return {
            "schema_version": "1.0",
            "status": "unavailable",
            "reason": "query_observation_unavailable",
            "asset_id": asset_id,
            "as_of": as_of_utc.isoformat(),
            "neighbors": [],
            "cohort_count": 0,
            "rights_scope_id": "synthetic-local",
            "synthetic": True,
            "memory_version": MEMORY_VERSION,
        }
    states, distances = predict_states(query_embedding, state_model)
    nearest = historical_neighbor_query(
        records,
        query_embedding,
        query_asset_id=asset_id,
        query_decision_us=query_decision_us,
        query_session_date=session,
        as_of_us=as_of_us,
        k=k,
        exclude_same_day=exclude_same_day,
    )
    state_id = int(states[0])
    ood_score = float(distances[0])
    transitions = np.asarray(manifest["transitions"]["probabilities"], dtype=np.float64)
    transition_probs = transition_predict(transitions, state_id)
    surprise: dict[str, Any] = {
        "available": False,
        "reason": "actual_not_matured_or_absent",
        "matured_surprise_ts": None,
        "value": None,
    }
    # Surprise is computed only if the query's future label is already mature.
    labels = load_labels(config, fold_id=fold_id, synthetic=synthetic)
    primary_horizon = int(manifest["primary_horizon_steps"])
    for label in labels:
        if (
            str(label.get("asset_id")) != asset_id
            or int(label.get("horizon_steps", 0)) != primary_horizon
            or not isinstance(label.get("decision_ts"), datetime)
            or _dt_to_us(label["decision_ts"]) != query_decision_us
        ):
            continue
        available = label.get("label_available_ts")
        if (
            bool(label.get("valid"))
            and label.get("Y_H") is not None
            and isinstance(available, datetime)
            and _dt_to_us(available) <= as_of_us
        ):
            surprise = {
                "available": True,
                "reason": None,
                "matured_surprise_ts": available.astimezone(UTC).isoformat(),
                "value": float(label["Y_H"]),
            }
        break
    return {
        "schema_version": "1.0",
        "status": nearest["status"],
        "reason": nearest["reason"],
        "asset_id": asset_id,
        "as_of": as_of_utc.isoformat(),
        "cohort_count": nearest["cohort_count"],
        "neighbors": nearest["neighbors"],
        "rights_scope_id": "synthetic-local",
        "synthetic": True,
        "memory_version": MEMORY_VERSION,
        "versions": manifest.get("versions", {}),
        "query_state_id": state_id,
        "ood_score": ood_score,
        "ood_threshold": float(manifest.get("ood_threshold", 0.0)),
        "ood_flag": bool(ood_score > float(manifest.get("ood_threshold", 0.0))),
        "transition_probabilities": transition_probs,
        "transition_predictor_note": "counts+Laplace probabilities; not a timing guarantee",
        "matured_surprise": surprise,
        "index_includes": manifest.get("index_includes"),
    }


__all__ = [
    "MEMORY_VERSION",
    "build_memory_index",
    "build_transition_matrix",
    "historical_neighbor_query",
    "memory_dir",
    "query_memory",
    "transition_predict",
]
