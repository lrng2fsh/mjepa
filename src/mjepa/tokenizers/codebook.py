"""T2 deterministic train-only MiniBatchKMeans patch codebook (doc 04)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from ..exceptions import ConfigError
from ..provenance import atomic_write_json, canonical_json_sha256
from .patches import (
    PAD_ID,
    PATCH_COUNT,
    PATCH_NUMERIC_WIDTH,
    PATCH_WIDTH,
    UNK_ID,
    patch_is_valid,
)

CODEBOOK_VERSION = "kmeans-v1"


def patch_vectors(
    patch_values: np.ndarray,
    patch_mask: np.ndarray,
    *,
    mask_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Build concatenated [values, mask*mask_weight] vectors and validity mask."""

    values = np.asarray(patch_values, dtype=np.float64)
    mask = np.asarray(patch_mask, dtype=bool)
    if values.shape != mask.shape or values.shape[-1] != PATCH_NUMERIC_WIDTH:
        raise ValueError("invalid patch values/mask")
    if not np.isfinite(float(mask_weight)) or float(mask_weight) <= 0.0:
        raise ValueError("mask_weight must be positive finite")
    if not np.all(np.isfinite(values)):
        raise ValueError("non-finite patch values")
    valid_patch = patch_is_valid(mask)
    values_by_mask = np.where(mask, values, 0.0)
    vectors = np.concatenate(
        [values_by_mask, mask.astype(np.float64) * float(mask_weight)], axis=-1
    )
    if vectors.shape[-1] != PATCH_WIDTH:
        raise ValueError("invalid codebook vector width")
    return vectors, valid_patch


@dataclass
class CodebookModel:
    centroids: np.ndarray
    k: int
    mask_weight: float
    ood_threshold: float
    ood_percentile: float
    version: str = CODEBOOK_VERSION
    feature_version: str = "surface-v1"
    train_hash: str = ""
    seed: int = 42
    pad_id: int = PAD_ID
    unk_id: int = UNK_ID
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.centroids.ndim != 2 or self.centroids.shape[1] != PATCH_WIDTH:
            raise ValueError("centroid shape must be [K,256]")
        if self.centroids.shape[0] != self.k or self.k < 1:
            raise ValueError("invalid codebook k")
        if not np.all(np.isfinite(self.centroids)):
            raise ValueError("non-finite centroids")
        if self.mask_weight <= 0.0 or not np.isfinite(self.mask_weight):
            raise ValueError("mask_weight must be positive finite")

    @property
    def fit_hash(self) -> str:
        return canonical_json_sha256(
            {
                "version": self.version,
                "feature_version": self.feature_version,
                "k": self.k,
                "mask_weight": self.mask_weight,
                "ood_threshold": self.ood_threshold,
                "ood_percentile": self.ood_percentile,
                "seed": self.seed,
                "train_hash": self.train_hash,
                "pad_id": self.pad_id,
                "unk_id": self.unk_id,
                "centroids": np.round(self.centroids, 12).tolist(),
            }
        )

    def transform(
        self,
        patch_values: np.ndarray,
        patch_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(patch_values)
        mask = np.asarray(patch_mask, dtype=bool)
        if values.shape != mask.shape or values.shape[-1] != PATCH_NUMERIC_WIDTH:
            raise ValueError("invalid patch values/mask")
        if values.ndim < 2 or values.shape[-2] != PATCH_COUNT:
            raise ValueError("patch axis must be size 32")
        vectors, valid_patch = patch_vectors(
            values, mask, mask_weight=self.mask_weight
        )
        flat_vectors = vectors.reshape(-1, PATCH_WIDTH)
        flat_valid = valid_patch.reshape(-1)
        ids = np.full(flat_vectors.shape[0], PAD_ID, dtype=np.int64)
        distances = np.zeros(flat_vectors.shape[0], dtype=np.float64)
        valid_indices = np.flatnonzero(flat_valid)
        if valid_indices.size:
            valid_vectors = flat_vectors[valid_indices]
            x_norm = np.sum(valid_vectors * valid_vectors, axis=1)
            c_norm = np.sum(self.centroids * self.centroids, axis=1)
            squared = (
                x_norm[:, None]
                + c_norm[None, :]
                - 2.0 * (valid_vectors @ self.centroids.T)
            )
            squared = np.maximum(squared, 0.0)
            nearest = np.argmin(squared, axis=1)
            nearest_dist = np.sqrt(
                squared[np.arange(valid_indices.size), nearest]
            )
            assigned = nearest + 2
            assigned = np.where(
                nearest_dist > self.ood_threshold, UNK_ID, assigned
            )
            ids[valid_indices] = assigned.astype(np.int64)
            distances[valid_indices] = nearest_dist
        output_shape = (*values.shape[:-1],)
        return ids.reshape(output_shape), distances.reshape(output_shape)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "tokenizer": "kmeans",
            "version": self.version,
            "feature_version": self.feature_version,
            "k": int(self.k),
            "mask_weight": float(self.mask_weight),
            "ood_threshold": float(self.ood_threshold),
            "ood_percentile": float(self.ood_percentile),
            "train_hash": self.train_hash,
            "seed": int(self.seed),
            "pad_id": int(self.pad_id),
            "unk_id": int(self.unk_id),
            "fit_hash": self.fit_hash,
            "diagnostics": self.diagnostics,
        }


def _select_balanced_vectors(
    vectors: np.ndarray,
    valid_patch: np.ndarray,
    *,
    max_patches: int,
    seed: int,
    asset_ids: np.ndarray | None = None,
    session_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    flat_vectors = vectors.reshape(-1, PATCH_WIDTH)
    flat_valid = valid_patch.reshape(-1)
    num_patches_per_sample = valid_patch.shape[-1]
    if asset_ids is None or session_ids is None:
        groups = np.zeros(flat_vectors.shape[0], dtype=np.int64)
    else:
        assets = np.repeat(np.asarray(asset_ids), num_patches_per_sample)
        sessions = np.repeat(np.asarray(session_ids), num_patches_per_sample)
        asset_codes = {value: idx for idx, value in enumerate(sorted(set(assets.tolist())))}
        session_codes = {
            value: idx for idx, value in enumerate(sorted(set(sessions.tolist())))
        }
        groups = np.asarray(
            [
                asset_codes[asset] * 100000 + session_codes[session]
                for asset, session in zip(assets, sessions, strict=True)
            ],
            dtype=np.int64,
        )
    unique_groups = sorted(set(groups.tolist()))
    if not unique_groups:
        raise ConfigError("no patch groups available")
    per_group_cap = max(1, int(max_patches) // len(unique_groups))
    rng = np.random.default_rng(seed)
    selected_chunks: list[np.ndarray] = []
    selected_groups: list[np.ndarray] = []
    for group in unique_groups:
        indices = np.flatnonzero(flat_valid & (groups == group))
        if indices.size == 0:
            continue
        if indices.size > per_group_cap:
            chosen = np.sort(
                rng.choice(indices.size, size=per_group_cap, replace=False)
            )
            indices = indices[chosen]
        selected_chunks.append(flat_vectors[indices])
        selected_groups.append(np.full(indices.size, group, dtype=np.int64))
    if not selected_chunks:
        return np.zeros((0, PATCH_WIDTH), dtype=np.float64), np.zeros(0, dtype=np.int64)
    X = np.vstack(selected_chunks)
    group_array = np.concatenate(selected_groups)
    if X.shape[0] > max_patches:
        chosen = np.sort(
            rng.choice(X.shape[0], size=int(max_patches), replace=False)
        )
        X = X[chosen]
        group_array = group_array[chosen]
    return X, group_array


def fit_codebook_vectors(
    vectors: np.ndarray,
    *,
    k: int = 64,
    seed: int = 42,
    mask_weight: float = 0.25,
    ood_percentile: float = 0.99,
    train_hash: str = "",
    feature_version: str = "surface-v1",
    max_patches: int = 100000,
    valid_patch: np.ndarray | None = None,
    asset_ids: np.ndarray | None = None,
    session_ids: np.ndarray | None = None,
) -> CodebookModel:
    X = np.asarray(vectors, dtype=np.float64)
    if X.ndim < 2 or X.shape[-1] != PATCH_WIDTH:
        raise ValueError("vectors must be [...,256]")
    patch_shape = X.shape[:-1]
    X_flat = X.reshape(-1, PATCH_WIDTH)
    if valid_patch is not None:
        vp = np.asarray(valid_patch, dtype=bool)
        if vp.shape != patch_shape:
            if vp.size != X_flat.shape[0]:
                raise ValueError("valid_patch shape mismatch")
            vp = vp.reshape(-1)
        else:
            vp = vp.reshape(-1)
    else:
        vp = np.ones(X_flat.shape[0], dtype=bool)
    if asset_ids is not None or session_ids is not None:
        if asset_ids is None or session_ids is None:
            raise ValueError("asset_ids and session_ids must be supplied together")
        if X_flat.shape[0] % PATCH_COUNT != 0:
            raise ValueError("flattened patches must be divisible by 32")
        selected_X, _groups = _select_balanced_vectors(
            X_flat.reshape(-1, PATCH_COUNT, PATCH_WIDTH),
            vp.reshape(-1, PATCH_COUNT),
            max_patches=max_patches,
            seed=seed,
            asset_ids=asset_ids,
            session_ids=session_ids,
        )
    else:
        flat_indices = np.flatnonzero(vp)
        if flat_indices.size == 0:
            raise ConfigError("no valid patches for codebook fit")
        rng = np.random.default_rng(seed)
        if flat_indices.size > max_patches:
            chosen = np.sort(
                rng.choice(flat_indices.size, size=int(max_patches), replace=False)
            )
            flat_indices = flat_indices[chosen]
        selected_X = X_flat[flat_indices]
    if selected_X.shape[0] == 0:
        raise ConfigError("no valid patches for codebook fit")
    effective_k = int(min(k, selected_X.shape[0]))
    if effective_k < 1:
        raise ConfigError("codebook k must be positive")
    model = MiniBatchKMeans(
        n_clusters=effective_k,
        random_state=int(seed),
        n_init=3,
        max_iter=100,
        batch_size=min(1024, max(1, selected_X.shape[0])),
        reassignment_ratio=0.0,
    )
    model.fit(selected_X)
    centroids = np.asarray(model.cluster_centers_, dtype=np.float64)
    x_norm = np.sum(selected_X * selected_X, axis=1)
    c_norm = np.sum(centroids * centroids, axis=1)
    squared = (
        x_norm[:, None] + c_norm[None, :] - 2.0 * (selected_X @ centroids.T)
    )
    squared = np.maximum(squared, 0.0)
    nearest = np.argmin(squared, axis=1)
    nearest_dist = np.sqrt(squared[np.arange(selected_X.shape[0]), nearest])
    threshold = float(np.quantile(nearest_dist, ood_percentile, method="linear"))
    assigned = nearest + 2
    assigned_final = np.where(nearest_dist > threshold, UNK_ID, assigned)
    counts = {
        int(code): int(np.sum(assigned_final == code))
        for code in range(2, effective_k + 2)
    }
    total = max(1, assigned_final.size)
    probabilities = np.asarray(
        [counts[code] / total for code in range(2, effective_k + 2)],
        dtype=np.float64,
    )
    nonzero = probabilities[probabilities > 0]
    entropy = (
        float(-np.sum(nonzero * np.log(nonzero))) if nonzero.size else 0.0
    )
    normalized_entropy = (
        entropy / np.log(effective_k) if effective_k > 1 else 0.0
    )
    diagnostics = {
        "selected_patches": int(selected_X.shape[0]),
        "k_requested": int(k),
        "k_effective": int(effective_k),
        "usage_counts": {str(code): count for code, count in counts.items()},
        "dead_codes": int(sum(1 for count in counts.values() if count == 0)),
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "distortion_mean_distance": float(np.mean(nearest_dist)),
        "ood_fraction": float(np.mean(nearest_dist > threshold)),
        "ood_threshold": threshold,
        "unk_count": int(np.sum(assigned_final == UNK_ID)),
        "mask_coverage_mean": (
            float(np.mean(selected_X[:, PATCH_NUMERIC_WIDTH:] / mask_weight))
            if mask_weight > 0.0
            else 0.0
        ),
        "train_hash": train_hash,
        "seed": int(seed),
        "max_patches": int(max_patches),
    }
    return CodebookModel(
        centroids=centroids,
        k=effective_k,
        mask_weight=float(mask_weight),
        ood_threshold=threshold,
        ood_percentile=float(ood_percentile),
        version=CODEBOOK_VERSION,
        feature_version=feature_version,
        train_hash=train_hash,
        seed=int(seed),
        diagnostics=diagnostics,
    )


def fit_codebook(
    patch_values: np.ndarray,
    patch_mask: np.ndarray,
    *,
    k: int = 64,
    seed: int = 42,
    mask_weight: float = 0.25,
    ood_percentile: float = 0.99,
    max_patches: int = 100000,
    train_hash: str = "",
    feature_version: str = "surface-v1",
    asset_ids: np.ndarray | None = None,
    session_ids: np.ndarray | None = None,
) -> CodebookModel:
    vectors, valid_patch = patch_vectors(
        patch_values, patch_mask, mask_weight=mask_weight
    )
    return fit_codebook_vectors(
        vectors,
        k=k,
        seed=seed,
        mask_weight=mask_weight,
        ood_percentile=ood_percentile,
        train_hash=train_hash,
        feature_version=feature_version,
        max_patches=max_patches,
        valid_patch=valid_patch,
        asset_ids=asset_ids,
        session_ids=session_ids,
    )


def save_codebook(directory: Path, codebook: CodebookModel) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    from ..features.dataset import _write_npz_deterministic

    vectors_path = directory / "codebook.npz"
    digest = _write_npz_deterministic(
        vectors_path,
        {
            "centroids": codebook.centroids.astype(np.float64),
            "metadata": np.asarray(
                [codebook.k, codebook.ood_threshold, codebook.mask_weight],
                dtype=np.float64,
            ),
        },
    )
    manifest = {
        **codebook.to_dict(),
        "codebook_file": vectors_path.name,
        "codebook_sha256": digest,
    }
    manifest_path = directory / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        "codebook_path": str(vectors_path),
        "manifest_path": str(manifest_path),
        "codebook_sha256": digest,
        "fit_hash": codebook.fit_hash,
    }


def load_codebook(directory: str | Path) -> CodebookModel:
    dir_path = Path(directory)
    manifest_path = dir_path / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigError(f"codebook manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(dir_path / str(manifest["codebook_file"]), allow_pickle=False) as archive:
        centroids = np.asarray(archive["centroids"], dtype=np.float64)
    return CodebookModel(
        centroids=centroids,
        k=int(manifest["k"]),
        mask_weight=float(manifest["mask_weight"]),
        ood_threshold=float(manifest["ood_threshold"]),
        ood_percentile=float(manifest["ood_percentile"]),
        version=str(manifest["version"]),
        feature_version=str(manifest["feature_version"]),
        train_hash=str(manifest["train_hash"]),
        seed=int(manifest["seed"]),
        pad_id=int(manifest.get("pad_id", PAD_ID)),
        unk_id=int(manifest.get("unk_id", UNK_ID)),
        diagnostics=dict(manifest.get("diagnostics", {})),
    )


__all__ = [
    "CODEBOOK_VERSION",
    "CodebookModel",
    "fit_codebook",
    "fit_codebook_vectors",
    "load_codebook",
    "patch_vectors",
    "save_codebook",
]
