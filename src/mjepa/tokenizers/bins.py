"""T1 human-quantile patch bins (training-only thresholds)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..provenance import canonical_json_sha256
from .patches import PATCH_NUMERIC_WIDTH, patch_is_valid

DEFAULT_BIN_QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)


@dataclass
class HumanBins:
    thresholds: np.ndarray
    quantiles: tuple[float, ...]
    version: str = "bins-v1"
    train_hash: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.thresholds.shape != (16, len(self.quantiles)):
            raise ValueError("thresholds must have shape (16, n_quantiles)")

    @property
    def fit_hash(self) -> str:
        return canonical_json_sha256(
            {
                "version": self.version,
                "quantiles": list(self.quantiles),
                "thresholds": self.thresholds.tolist(),
            }
        )

    def transform(
        self, patch_values: np.ndarray, patch_mask: np.ndarray
    ) -> np.ndarray:
        values = np.asarray(patch_values, dtype=np.float64)
        mask = np.asarray(patch_mask, dtype=bool)
        if values.shape != mask.shape or values.shape[-1] != PATCH_NUMERIC_WIDTH:
            raise ValueError("invalid patch values/mask")
        patch_count = values.shape[-2]
        # Patch mean per channel over valid cells (4 moneyness x 2 expiry = 8 cells).
        reshaped_values = values.reshape(*values.shape[:-1], 8, 16)
        reshaped_mask = mask.reshape(*mask.shape[:-1], 8, 16)
        counts = np.sum(reshaped_mask, axis=-2)
        sums = np.sum(np.where(reshaped_mask, reshaped_values, 0.0), axis=-2)
        means = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums, dtype=np.float64),
            where=counts > 0,
        )
        valid_patch = patch_is_valid(mask)
        bins = np.full((*values.shape[:-2], patch_count, 16), -1, dtype=np.int8)
        for channel in range(16):
            valid = (counts[..., channel] > 0) & valid_patch
            if not np.any(valid):
                continue
            thresholds = self.thresholds[channel]
            bucket = np.searchsorted(
                thresholds, means[..., channel], side="right"
            )
            bins[..., channel] = np.where(valid, bucket, -1).astype(np.int8)
        return bins

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokenizer": "bins",
            "version": self.version,
            "quantiles": list(self.quantiles),
            "thresholds": self.thresholds.tolist(),
            "train_hash": self.train_hash,
            "fit_hash": self.fit_hash,
            "diagnostics": self.diagnostics,
        }


def fit_human_bins(
    patch_values: np.ndarray,
    patch_mask: np.ndarray,
    *,
    quantiles: tuple[float, ...] = DEFAULT_BIN_QUANTILES,
    train_hash: str = "",
) -> HumanBins:
    values = np.asarray(patch_values, dtype=np.float64)
    mask = np.asarray(patch_mask, dtype=bool)
    if values.shape != mask.shape or values.shape[-1] != PATCH_NUMERIC_WIDTH:
        raise ValueError("invalid patch values/mask")
    valid_patch = patch_is_valid(mask)
    flat_values = values.reshape(-1, 8, 16)
    flat_mask = mask.reshape(-1, 8, 16)
    flat_valid = valid_patch.reshape(-1)
    counts = np.sum(flat_mask, axis=-2)
    sums = np.sum(np.where(flat_mask, flat_values, 0.0), axis=-2)
    means = np.divide(
        sums,
        counts,
        out=np.zeros_like(sums, dtype=np.float64),
        where=counts > 0,
    )
    thresholds = np.zeros((16, len(quantiles)), dtype=np.float64)
    tie_counts: list[int] = []
    observed_counts: list[int] = []
    for channel in range(16):
        channel_values = means[flat_valid & (counts[:, channel] > 0), channel]
        observed_counts.append(int(channel_values.size))
        if channel_values.size == 0:
            thresholds[channel, :] = 0.0
            tie_counts.append(0)
        else:
            thresholds[channel, :] = np.quantile(
                channel_values, quantiles, method="linear"
            )
            unique = np.unique(channel_values)
            tie_counts.append(int(channel_values.size - unique.size))
    bins = HumanBins(
        thresholds=thresholds,
        quantiles=tuple(float(q) for q in quantiles),
        train_hash=train_hash,
    )
    encoded = bins.transform(patch_values, patch_mask)
    bin_counts = [
        [int(np.sum(encoded[..., channel] == bucket)) for bucket in range(6)]
        for channel in range(16)
    ]
    tied_thresholds = [
        int(np.sum(np.isclose(thresholds[channel, 1:], thresholds[channel, :-1])))
        for channel in range(16)
    ]
    bins.diagnostics = {
        "valid_patch_count": int(np.sum(flat_valid)),
        "total_patch_count": int(flat_valid.size),
        "mask_coverage_mean": (
            float(np.mean(flat_mask)) if flat_mask.size else 0.0
        ),
        "observed_patch_counts_by_channel": observed_counts,
        "tie_counts_by_channel": tie_counts,
        "tied_threshold_counts_by_channel": tied_thresholds,
        "bin_counts_by_channel": bin_counts,
        "missing_count": int(np.sum(encoded < 0)),
    }
    return bins


__all__ = ["DEFAULT_BIN_QUANTILES", "HumanBins", "fit_human_bins"]
