"""TokenBatch typed interface and primary continuous numeric tokenizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .patches import extract_patches


@dataclass
class TokenBatch:
    values: np.ndarray
    mask: np.ndarray
    context: np.ndarray
    context_mask: np.ndarray
    asset_id: np.ndarray
    decision_ts: np.ndarray
    version: str
    train_hash: str
    feature_version: str
    patch_ids: np.ndarray | None = None

    def validate(self) -> None:
        values = np.asarray(self.values)
        mask = np.asarray(self.mask)
        context = np.asarray(self.context)
        context_mask = np.asarray(self.context_mask)
        asset_id = np.asarray(self.asset_id)
        decision_ts = np.asarray(self.decision_ts)
        if values.ndim != 6 or values.shape[-4:] != (2, 16, 8, 16):
            raise ValueError("TokenBatch.values must be [B,T,2,16,8,16]")
        if mask.shape != values.shape:
            raise ValueError("TokenBatch.mask must equal values shape")
        if context.ndim != 3 or context.shape[:2] != values.shape[:2] or context.shape[-1] != 12:
            raise ValueError("TokenBatch.context must be [B,T,12]")
        if context_mask.shape != context.shape:
            raise ValueError("TokenBatch.context_mask must equal context shape")
        if asset_id.shape != (values.shape[0],):
            raise ValueError("TokenBatch.asset_id must be [B]")
        if decision_ts.shape != values.shape[:2]:
            raise ValueError("TokenBatch.decision_ts must be [B,T]")
        if self.patch_ids is not None:
            if self.patch_ids.shape != (*values.shape[:2], 32):
                raise ValueError("TokenBatch.patch_ids must be [B,T,32]")
            if self.patch_ids.dtype != np.int64:
                raise ValueError("TokenBatch.patch_ids must be int64")
        if not self.version or not self.feature_version or not self.train_hash:
            raise ValueError("TokenBatch version/train_hash/feature_version required")
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(context)):
            raise ValueError("TokenBatch contains non-finite values")


class Tokenizer(Protocol):
    def fit(
        self,
        train_iter: Any,
        *,
        train_manifest: Any,
        seed: int,
    ) -> Any: ...

    def transform(self, snapshot_batch: Any) -> TokenBatch: ...

    def manifest(self) -> dict[str, Any]: ...


class ContinuousTokenizer:
    """T0 continuous tokenizer preserving exact normalized surfaces/masks."""

    def __init__(
        self,
        *,
        feature_version: str = "surface-v1",
        train_hash: str = "untrained",
        version: str = "continuous-v1",
    ) -> None:
        self.feature_version = feature_version
        self.train_hash = train_hash
        self.version = version

    def fit(
        self,
        train_iter: Any,
        *,
        train_manifest: Any,
        seed: int,
    ) -> ContinuousTokenizer:
        del train_iter, seed
        if isinstance(train_manifest, str):
            self.train_hash = train_manifest
        elif isinstance(train_manifest, dict):
            self.train_hash = str(
                train_manifest.get("feature_sha256")
                or train_manifest.get("split_sha256")
                or "manifest"
            )
        else:
            self.train_hash = "manifest"
        return self

    def transform(
        self,
        snapshot_batch: Any,
    ) -> TokenBatch:
        required = {
            "surface",
            "surface_mask",
            "context",
            "context_mask",
            "asset_id",
            "decision_ts",
        }
        if not isinstance(snapshot_batch, dict):
            raise ValueError("snapshot_batch must be a mapping")
        missing = sorted(required - set(snapshot_batch))
        if missing:
            raise ValueError(
                f"snapshot_batch mapping is missing required keys: {missing}"
            )
        surfaces = np.asarray(snapshot_batch["surface"], dtype=np.float32)
        mask = np.asarray(snapshot_batch["surface_mask"], dtype=bool)
        context = np.asarray(snapshot_batch["context"], dtype=np.float32)
        context_mask = np.asarray(snapshot_batch["context_mask"], dtype=bool)
        asset_id = np.asarray(snapshot_batch["asset_id"], dtype=np.int64)
        decision_ts = np.asarray(snapshot_batch["decision_ts"], dtype=np.int64)
        patch_ids = snapshot_batch.get("patch_ids")
        batch = TokenBatch(
            values=np.where(mask, surfaces, 0.0).astype(np.float32),
            mask=mask,
            context=np.where(context_mask, context, 0.0).astype(np.float32),
            context_mask=context_mask,
            asset_id=asset_id,
            decision_ts=decision_ts,
            version=self.version,
            train_hash=self.train_hash,
            feature_version=self.feature_version,
            patch_ids=(
                None
                if patch_ids is None
                else np.asarray(patch_ids, dtype=np.int64)
            ),
        )
        batch.validate()
        return batch

    def populate_patch_ids(
        self, batch: TokenBatch, codebook: Any
    ) -> TokenBatch:
        if batch.values.ndim != 6:
            raise ValueError("invalid batch")
        shape = batch.values.shape
        patches, patch_masks = extract_patches(batch.values, batch.mask)
        ids, _ = codebook.transform(patches, patch_masks)
        batch.patch_ids = np.asarray(ids, dtype=np.int64).reshape(
            *shape[:-4], 32
        )
        batch.validate()
        return batch

    def manifest(self) -> dict[str, Any]:
        return {
            "tokenizer": "continuous",
            "version": self.version,
            "feature_version": self.feature_version,
            "train_hash": self.train_hash,
        }


__all__ = ["ContinuousTokenizer", "TokenBatch", "Tokenizer"]
