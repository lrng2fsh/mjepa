"""Fold-only patch tokenizer fitting, token export and audit (M05)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..config import config_raw
from ..data.calendar import local_session_date
from ..data.splits import load_split_samples, write_split_samples
from ..exceptions import ConfigError, RightsError
from ..features.dataset import (
    SURFACE_FEATURE_VERSION,
    _fold_feature_dir,
    _write_npz_deterministic,
)
from ..provenance import atomic_write_json, canonical_json_sha256, sha256_file
from ..types import LoadedConfig
from .bins import fit_human_bins
from .codebook import (
    CodebookModel,
    fit_codebook_vectors,
    load_codebook,
    patch_vectors,
    save_codebook,
)
from .patches import PATCH_NUMERIC_WIDTH, extract_patches

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _dt_to_us(value: datetime) -> int:
    delta = value.astimezone(UTC) - EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def tokenizer_dir(
    config: LoadedConfig, fold_id: str, *, method: str, synthetic: bool
) -> Path:
    suffix = "synthetic" if synthetic else "real"
    return config.data_dir / "tokenizers" / f"{fold_id}_{suffix}" / method


def _split_manifest(
    config: LoadedConfig, fold_id: str, synthetic: bool
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        return dict(loaded["manifest"]), list(loaded["samples"])
    except ConfigError:
        from ..data.ingest import canonical_store_for_config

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
        loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        del result
        return dict(loaded["manifest"]), list(loaded["samples"])


def _fold_sessions(split_manifest: dict[str, Any]) -> list[str]:
    ranges = split_manifest.get("session_ranges", {})
    sessions: set[str] = set()
    if isinstance(ranges, dict):
        for info in ranges.values():
            if isinstance(info, dict):
                sessions.update(str(item) for item in info.get("sessions", []))
    return sorted(sessions)


def _group_training_samples(
    samples: list[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sample in samples:
        if str(sample.get("role")) != "train":
            continue
        t = sample.get("t")
        if not isinstance(t, datetime):
            continue
        asset = str(sample["asset_id"])
        session = local_session_date(t).isoformat()
        grouped.setdefault((asset, session), []).append(sample)
    return grouped


def _collect_selected_vectors(
    config: LoadedConfig,
    fold_id: str,
    *,
    synthetic: bool,
    max_patches: int,
    seed: int,
    mask_weight: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    split_manifest, samples = _split_manifest(config, fold_id, synthetic)
    feature_manifest_path = (
        _fold_feature_dir(config, fold_id, synthetic=synthetic) / "manifest.json"
    )
    feature_manifest = (
        json.loads(feature_manifest_path.read_text(encoding="utf-8"))
        if feature_manifest_path.is_file()
        else {}
    )
    feature_manifest_sha = (
        sha256_file(feature_manifest_path) if feature_manifest_path.is_file() else None
    )
    groups = _group_training_samples(samples)
    if not groups:
        raise ConfigError("no training samples available for tokenizer fit")
    per_group_cap = max(1, int(max_patches) // len(groups))
    rng = np.random.default_rng(int(seed))
    selected_chunks: list[np.ndarray] = []
    group_summaries: dict[str, Any] = {}
    valid_count = 0
    available_valid_count = 0
    mask_sum = 0.0
    mask_cells = 0
    for (asset, session), group in sorted(groups.items()):
        feature_file = (
            _fold_feature_dir(config, fold_id, synthetic=synthetic)
            / "data"
            / asset
            / f"{session}.npz"
        )
        if not feature_file.is_file():
            raise ConfigError(f"feature file missing for tokenizer fit: {feature_file}")
        with np.load(feature_file, allow_pickle=False) as archive:
            decision_us = np.asarray(archive["decision_ts_us"])
            surface = np.asarray(archive["surface"])
            surface_mask = np.asarray(archive["surface_mask"]).astype(bool)
        lookup = {int(value): index for index, value in enumerate(decision_us)}
        group_vectors: list[np.ndarray] = []
        group_valid = 0
        for sample in group:
            t = sample.get("t")
            if not isinstance(t, datetime):
                continue
            index = lookup.get(_dt_to_us(t))
            if index is None:
                continue
            patches, patch_masks = extract_patches(surface[index], surface_mask[index])
            vectors, patch_valid = patch_vectors(
                patches, patch_masks, mask_weight=mask_weight
            )
            valid_vectors = vectors[patch_valid]
            if valid_vectors.shape[0]:
                group_vectors.append(valid_vectors)
                group_valid += int(valid_vectors.shape[0])
                available_valid_count += int(valid_vectors.shape[0])
                mask_sum += float(
                    np.sum(valid_vectors[:, PATCH_NUMERIC_WIDTH:] / mask_weight)
                )
                mask_cells += int(valid_vectors.shape[0]) * PATCH_NUMERIC_WIDTH
        if not group_vectors:
            group_summaries[f"{asset}/{session}"] = {"selected": 0, "available": 0}
            continue
        group_matrix = np.vstack(group_vectors)
        if group_matrix.shape[0] > per_group_cap:
            chosen = np.sort(
                rng.choice(group_matrix.shape[0], size=per_group_cap, replace=False)
            )
            group_matrix = group_matrix[chosen]
        selected_chunks.append(group_matrix)
        valid_count += int(group_matrix.shape[0])
        group_summaries[f"{asset}/{session}"] = {
            "selected": int(group_matrix.shape[0]),
            "available": group_valid,
        }
    if not selected_chunks:
        raise ConfigError("no valid patches available for tokenizer fit")
    selected = np.vstack(selected_chunks)
    if selected.shape[0] > max_patches:
        chosen = np.sort(
            rng.choice(selected.shape[0], size=int(max_patches), replace=False)
        )
        selected = selected[chosen]
    train_hash = canonical_json_sha256(
        {
            "feature_sha256": feature_manifest.get("feature_sha256"),
            "feature_manifest_sha256": feature_manifest_sha,
            "split_sha256": split_manifest.get("split_sha256"),
            "seed": int(seed),
            "max_patches": int(max_patches),
            "selected_patches": int(selected.shape[0]),
            "groups": len(groups),
        }
    )
    metadata = {
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "feature_version": SURFACE_FEATURE_VERSION,
        "feature_manifest_sha256": feature_manifest_sha,
        "feature_sha256": feature_manifest.get("feature_sha256"),
        "split_sha256": split_manifest.get("split_sha256"),
        "config_sha256": config.sha256,
        "seed": int(seed),
        "max_patches": int(max_patches),
        "per_group_cap": per_group_cap,
        "training_groups": len(groups),
        "selected_patches": int(selected.shape[0]),
        "available_valid_patches": int(available_valid_count),
        "sampled_valid_patches_before_global_cap": int(valid_count),
        "mask_coverage_mean": (
            mask_sum / mask_cells if mask_cells else 0.0
        ),
        "train_hash": train_hash,
        "group_summaries": group_summaries,
    }
    return selected, metadata


def _export_token_ids(
    config: LoadedConfig,
    fold_id: str,
    *,
    method: str,
    codebook: CodebookModel,
    split_manifest: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    token_entries: dict[str, Any] = {}
    fold_dir = _fold_feature_dir(config, fold_id, synthetic=True) / "data"
    tokens_root = output_root / "tokens"
    sessions = _fold_sessions(split_manifest)
    if fold_dir.is_dir():
        for asset_dir in sorted(path for path in fold_dir.iterdir() if path.is_dir()):
            asset = asset_dir.name
            for session in sessions:
                feature_file = asset_dir / f"{session}.npz"
                if not feature_file.is_file():
                    continue
                with np.load(feature_file, allow_pickle=False) as archive:
                    surface = np.asarray(archive["surface"])
                    surface_mask = np.asarray(archive["surface_mask"]).astype(bool)
                    decision_us = np.asarray(archive["decision_ts_us"])
                patches, patch_masks = extract_patches(surface, surface_mask)
                ids, distances = codebook.transform(patches, patch_masks)
                out_path = tokens_root / asset / f"{session}.npz"
                digest = _write_npz_deterministic(
                    out_path,
                    {
                        "patch_ids": ids.astype(np.int64),
                        "distances": distances.astype(np.float32),
                        "decision_ts_us": decision_us,
                    },
                )
                token_entries[f"{asset}/{session}"] = {
                    "path": out_path.relative_to(output_root).as_posix(),
                    "sha256": digest,
                    "bytes": out_path.stat().st_size,
                    "decisions": int(ids.shape[0]),
                    "pad_count": int(np.sum(ids == 0)),
                    "unk_count": int(np.sum(ids == 1)),
                    "valid_tokens": int(np.sum(ids >= 2)),
                }
    return token_entries


def tokenize_fit(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    method: str = "kmeans",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data tokenizer fit requires written rights confirmation")
    raw = config_raw(config)
    token_cfg = raw["tokenization"]
    train_cfg = raw["train"]
    assert isinstance(token_cfg, dict)
    assert isinstance(train_cfg, dict)
    if method not in {"kmeans", "bins"}:
        raise ConfigError(f"unknown tokenizer method: {method}")
    max_patches = int(token_cfg["codebook_max_patches"])
    seed = int(train_cfg["final_seed"])
    mask_weight = float(token_cfg["mask_distance_weight"])
    ood_percentile = float(token_cfg["ood_percentile"])
    selected, metadata = _collect_selected_vectors(
        config,
        fold_id,
        synthetic=synthetic,
        max_patches=max_patches,
        seed=seed,
        mask_weight=mask_weight,
    )
    out_dir = tokenizer_dir(config, fold_id, method=method, synthetic=synthetic)
    if method == "kmeans":
        codebook = fit_codebook_vectors(
            selected,
            k=int(token_cfg["codebook_k"]),
            seed=seed,
            mask_weight=mask_weight,
            ood_percentile=ood_percentile,
            train_hash=str(metadata["train_hash"]),
            feature_version=SURFACE_FEATURE_VERSION,
            max_patches=max_patches,
            valid_patch=np.ones(selected.shape[0], dtype=bool),
        )
        codebook.diagnostics.update(
            {
                "mask_coverage_mean": metadata["mask_coverage_mean"],
                "training_groups": metadata["training_groups"],
                "selected_patches": metadata["selected_patches"],
            }
        )
        saved = save_codebook(out_dir, codebook)
        split_manifest, _ = _split_manifest(config, fold_id, synthetic)
        token_entries = _export_token_ids(
            config,
            fold_id,
            method=method,
            codebook=codebook,
            split_manifest=split_manifest,
            output_root=out_dir,
        )
        manifest_path = Path(saved["manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(
            {
                **metadata,
                "tokenizer": "kmeans",
                "method": "kmeans",
                "tokens": token_entries,
                "token_file_count": len(token_entries),
                "metadata": metadata,
            }
        )
        manifest["manifest_hash"] = canonical_json_sha256(
            {key: value for key, value in manifest.items() if key != "manifest_hash"}
        )
        atomic_write_json(manifest_path, manifest, canonical=True)
        return {
            "status": "fitted",
            "method": "kmeans",
            "fold": fold_id,
            "synthetic": True,
            "tokenizer_version": codebook.version,
            "feature_version": codebook.feature_version,
            "k": codebook.k,
            "train_hash": codebook.train_hash,
            "fit_hash": codebook.fit_hash,
            "codebook_path": saved["codebook_path"],
            "codebook_sha256": saved["codebook_sha256"],
            "manifest_path": saved["manifest_path"],
            "selected_patches": metadata["selected_patches"],
            "token_file_count": len(token_entries),
            "diagnostics": codebook.diagnostics,
        }
    # T1 human bins fitted on the same selected training patch vectors.
    count = (selected.shape[0] // 32) * 32
    if count < 32:
        padded = np.zeros((1, 32, 128), dtype=np.float64)
        padded_mask = np.zeros((1, 32, 128), dtype=bool)
        padded[0, : selected.shape[0], :] = selected[:, :128]
        padded_mask[0, : selected.shape[0], :] = selected[:, 128:] > 0
    else:
        trimmed = selected[:count]
        padded = trimmed[:, :128].reshape(-1, 32, 128)
        padded_mask = (trimmed[:, 128:] > 0).reshape(-1, 32, 128)
    bins = fit_human_bins(
        padded,
        padded_mask,
        train_hash=str(metadata["train_hash"]),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        **bins.to_dict(),
        **metadata,
        "method": "bins",
        "tokenizer": "bins",
        "diagnostics": {
            **bins.diagnostics,
            "selected_patches": int(metadata["selected_patches"]),
            "available_valid_patches": int(metadata["available_valid_patches"]),
            "mask_coverage_mean": float(metadata["mask_coverage_mean"]),
            "buckets": 6,
            "missing_value": -1,
            "quantiles": list(bins.quantiles),
        },
    }
    manifest["manifest_hash"] = canonical_json_sha256(manifest)
    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        "status": "fitted",
        "method": "bins",
        "fold": fold_id,
        "synthetic": True,
        "fit_hash": bins.fit_hash,
        "manifest_path": str(manifest_path),
        "selected_patches": metadata["selected_patches"],
        "diagnostics": manifest["diagnostics"],
    }


def tokenize_audit(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    method: str = "kmeans",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data tokenizer audit requires written rights confirmation")
    out_dir = tokenizer_dir(config, fold_id, method=method, synthetic=synthetic)
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigError(f"tokenizer manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[dict[str, Any]] = []
    recorded_manifest_hash = manifest.get("manifest_hash")
    if recorded_manifest_hash is not None:
        expected_manifest_hash = canonical_json_sha256(
            {key: value for key, value in manifest.items() if key != "manifest_hash"}
        )
        if expected_manifest_hash != recorded_manifest_hash:
            failures.append(
                {"file": "manifest.json", "reason": "manifest_hash_mismatch"}
            )
    if method == "kmeans":
        codebook_path = out_dir / str(manifest.get("codebook_file", "codebook.npz"))
        if not codebook_path.is_file():
            failures.append({"file": "codebook.npz", "reason": "missing"})
        else:
            try:
                codebook = load_codebook(out_dir)
                if codebook.fit_hash != manifest.get("fit_hash"):
                    failures.append({"file": "codebook.npz", "reason": "fit_hash_mismatch"})
            except Exception as exc:
                failures.append({"file": "codebook.npz", "reason": type(exc).__name__})
        token_entries = manifest.get("tokens", {})
        for key, entry in token_entries.items():
            path = out_dir / str(entry["path"])
            if not path.is_file():
                failures.append({"file": key, "reason": "missing"})
                continue
            if sha256_file(path) != entry.get("sha256"):
                failures.append({"file": key, "reason": "sha256_mismatch"})
        token_files_checked = len(token_entries)
        diagnostics = manifest.get("diagnostics", {})
        k = manifest.get("k")
        fit_hash = manifest.get("fit_hash")
        tokens_count = sum(int(entry.get("valid_tokens", 0)) for entry in token_entries.values())
        pad_count = sum(int(entry.get("pad_count", 0)) for entry in token_entries.values())
        unk_count = sum(int(entry.get("unk_count", 0)) for entry in token_entries.values())
    else:
        token_files_checked = 0
        diagnostics = manifest.get("diagnostics", {})
        k = None
        fit_hash = manifest.get("fit_hash")
        tokens_count = 0
        pad_count = 0
        unk_count = 0
    return {
        "status": "ok" if not failures else "warning",
        "method": method,
        "fold": fold_id,
        "synthetic": manifest.get("synthetic", True),
        "feature_version": manifest.get("feature_version"),
        "train_hash": manifest.get("train_hash"),
        "fit_hash": fit_hash,
        "k": k,
        "manifest_path": str(manifest_path),
        "manifest_hash": manifest.get("manifest_hash"),
        "token_files_checked": token_files_checked,
        "all_hashes_ok": not failures,
        "failures": failures,
        "diagnostics": diagnostics,
        "token_counts": {
            "valid_code_tokens": tokens_count,
            "pad_tokens": pad_count,
            "unk_tokens": unk_count,
        },
        "notes": [
            "codebook/thresholds fitted on training split patches only",
            "PAD=0 and UNK=1 reserved; code IDs start at 2",
            "token novelty is not alpha; numeric dataset retained",
        ],
    }


__all__ = ["tokenize_audit", "tokenize_fit", "tokenizer_dir"]
