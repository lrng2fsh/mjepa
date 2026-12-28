"""Train-only robust median/IQR normalization with masks and clipping (doc 03)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..provenance import atomic_write_json, canonical_json_sha256

SURFACE_CHANNEL_COUNT = 16
CONTEXT_CHANNEL_COUNT = 12


@dataclass
class RobustScaler:
    surface_median: np.ndarray
    surface_scale: np.ndarray
    context_median: np.ndarray
    context_scale: np.ndarray
    clip: float
    scale_floor: float
    surface_valid_counts: list[int] = field(default_factory=list)
    context_valid_counts: list[int] = field(default_factory=list)
    surface_clipped_fraction: list[float] = field(default_factory=list)
    context_clipped_fraction: list[float] = field(default_factory=list)
    seed: int = 42
    max_per_group: int = 512

    def __post_init__(self) -> None:
        if self.surface_median.shape != (SURFACE_CHANNEL_COUNT,):
            raise ValueError("surface_median must have shape (16,)")
        if self.surface_scale.shape != (SURFACE_CHANNEL_COUNT,):
            raise ValueError("surface_scale must have shape (16,)")
        if self.context_median.shape != (CONTEXT_CHANNEL_COUNT,):
            raise ValueError("context_median must have shape (12,)")
        if self.context_scale.shape != (CONTEXT_CHANNEL_COUNT,):
            raise ValueError("context_scale must have shape (12,)")
        if self.clip <= 0.0 or self.scale_floor <= 0.0:
            raise ValueError("clip and scale_floor must be positive")

    def apply_surface(
        self,
        values: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        mask_arr = np.asarray(mask, dtype=bool)
        if array.shape != mask_arr.shape or array.shape[-1] != SURFACE_CHANNEL_COUNT:
            raise ValueError("surface values/mask must share shape with last dim 16")
        scaled = (array - self.surface_median) / self.surface_scale
        scaled = np.clip(scaled, -self.clip, self.clip)
        scaled = np.where(mask_arr, scaled, 0.0)
        return scaled.astype(np.float32)

    def apply_context(
        self,
        values: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        mask_arr = np.asarray(mask, dtype=bool)
        if array.shape != mask_arr.shape or array.shape[-1] != CONTEXT_CHANNEL_COUNT:
            raise ValueError("context values/mask must share shape with last dim 12")
        scaled = (array - self.context_median) / self.context_scale
        scaled = np.clip(scaled, -self.clip, self.clip)
        scaled = np.where(mask_arr, scaled, 0.0)
        return scaled.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "clip": float(self.clip),
            "scale_floor": float(self.scale_floor),
            "seed": int(self.seed),
            "max_per_group": int(self.max_per_group),
            "surface_median": [float(x) for x in self.surface_median],
            "surface_scale": [float(x) for x in self.surface_scale],
            "context_median": [float(x) for x in self.context_median],
            "context_scale": [float(x) for x in self.context_scale],
            "surface_valid_counts": [int(x) for x in self.surface_valid_counts],
            "context_valid_counts": [int(x) for x in self.context_valid_counts],
            "surface_clipped_fraction": [float(x) for x in self.surface_clipped_fraction],
            "context_clipped_fraction": [float(x) for x in self.context_clipped_fraction],
        }

    @property
    def scaler_hash(self) -> str:
        return canonical_json_sha256(
            {
                "clip": float(self.clip),
                "scale_floor": float(self.scale_floor),
                "surface_median": [float(x) for x in self.surface_median],
                "surface_scale": [float(x) for x in self.surface_scale],
                "context_median": [float(x) for x in self.context_median],
                "context_scale": [float(x) for x in self.context_scale],
                "surface_valid_counts": [int(x) for x in self.surface_valid_counts],
                "context_valid_counts": [int(x) for x in self.context_valid_counts],
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RobustScaler:
        if payload.get("schema_version") != "1.0":
            raise ValueError("unsupported scaler schema version")
        return cls(
            surface_median=np.asarray(payload["surface_median"], dtype=np.float64),
            surface_scale=np.asarray(payload["surface_scale"], dtype=np.float64),
            context_median=np.asarray(payload["context_median"], dtype=np.float64),
            context_scale=np.asarray(payload["context_scale"], dtype=np.float64),
            clip=float(payload["clip"]),
            scale_floor=float(payload["scale_floor"]),
            surface_valid_counts=[int(x) for x in payload.get("surface_valid_counts", [])],
            context_valid_counts=[int(x) for x in payload.get("context_valid_counts", [])],
            surface_clipped_fraction=[
                float(x) for x in payload.get("surface_clipped_fraction", [])
            ],
            context_clipped_fraction=[
                float(x) for x in payload.get("context_clipped_fraction", [])
            ],
            seed=int(payload.get("seed", 42)),
            max_per_group=int(payload.get("max_per_group", 512)),
        )


class RobustScalerAccumulator:
    """Deterministic group-balanced accumulator for train-only scaler fitting."""

    def __init__(
        self,
        *,
        clip: float = 8.0,
        scale_floor: float = 1e-6,
        seed: int = 42,
        max_per_group: int = 512,
    ) -> None:
        if clip <= 0.0 or scale_floor <= 0.0:
            raise ValueError("clip and scale_floor must be positive")
        if max_per_group <= 0:
            raise ValueError("max_per_group must be positive")
        self.clip = float(clip)
        self.scale_floor = float(scale_floor)
        self.seed = int(seed)
        self.max_per_group = int(max_per_group)
        self._rng = np.random.default_rng(self.seed)
        self._surface: list[list[np.ndarray]] = [
            [] for _ in range(SURFACE_CHANNEL_COUNT)
        ]
        self._context: list[list[np.ndarray]] = [
            [] for _ in range(CONTEXT_CHANNEL_COUNT)
        ]

    def _sample(self, values: np.ndarray) -> np.ndarray:
        flat = values.reshape(-1)
        if flat.size == 0:
            return flat
        if flat.size > self.max_per_group:
            indices = self._rng.choice(
                flat.size, size=self.max_per_group, replace=False
            )
            indices.sort()
            flat = flat[indices]
        return np.asarray(flat, dtype=np.float64)

    def add_group(
        self,
        surface_values: np.ndarray,
        surface_mask: np.ndarray,
        context_values: np.ndarray,
        context_mask: np.ndarray,
    ) -> None:
        surface_array = np.asarray(surface_values, dtype=np.float64)
        surface_mask_arr = np.asarray(surface_mask, dtype=bool)
        context_array = np.asarray(context_values, dtype=np.float64)
        context_mask_arr = np.asarray(context_mask, dtype=bool)
        if (
            surface_array.shape[-1] != SURFACE_CHANNEL_COUNT
            or surface_mask_arr.shape != surface_array.shape
        ):
            raise ValueError("invalid surface arrays")
        if (
            context_array.shape[-1] != CONTEXT_CHANNEL_COUNT
            or context_mask_arr.shape != context_array.shape
        ):
            raise ValueError("invalid context arrays")
        for channel in range(SURFACE_CHANNEL_COUNT):
            vals = surface_array[..., channel][surface_mask_arr[..., channel]]
            finite = vals[np.isfinite(vals)]
            if finite.size:
                self._surface[channel].append(self._sample(finite))
        for channel in range(CONTEXT_CHANNEL_COUNT):
            vals = context_array[..., channel][context_mask_arr[..., channel]]
            finite = vals[np.isfinite(vals)]
            if finite.size:
                self._context[channel].append(self._sample(finite))

    def fit(self) -> RobustScaler:
        def fit_channels(
            samples: list[list[np.ndarray]],
        ) -> tuple[np.ndarray, np.ndarray, list[int], list[float]]:
            medians = np.zeros(len(samples), dtype=np.float64)
            scales = np.zeros(len(samples), dtype=np.float64)
            counts: list[int] = []
            clipped_fractions: list[float] = []
            for index, chunks in enumerate(samples):
                if not chunks:
                    medians[index] = 0.0
                    scales[index] = self.scale_floor
                    counts.append(0)
                    clipped_fractions.append(0.0)
                    continue
                values = np.concatenate(chunks).astype(np.float64)
                counts.append(int(values.size))
                median = float(np.percentile(values, 50.0))
                q25 = float(np.percentile(values, 25.0))
                q75 = float(np.percentile(values, 75.0))
                scale = max(q75 - q25, self.scale_floor)
                medians[index] = median
                scales[index] = scale
                normalized = (values - median) / scale
                clipped_fractions.append(
                    float(np.mean(np.abs(normalized) > self.clip))
                )
            return medians, scales, counts, clipped_fractions

        sm, ss, sc, sf = fit_channels(self._surface)
        cm, cs, cc, cf = fit_channels(self._context)
        return RobustScaler(
            surface_median=sm,
            surface_scale=ss,
            context_median=cm,
            context_scale=cs,
            clip=self.clip,
            scale_floor=self.scale_floor,
            surface_valid_counts=sc,
            context_valid_counts=cc,
            surface_clipped_fraction=sf,
            context_clipped_fraction=cf,
            seed=self.seed,
            max_per_group=self.max_per_group,
        )


def fit_robust_scaler(
    surface_values: np.ndarray,
    surface_mask: np.ndarray,
    context_values: np.ndarray,
    context_mask: np.ndarray,
    *,
    clip: float = 8.0,
    scale_floor: float = 1e-6,
    seed: int = 42,
    max_per_group: int = 512,
) -> RobustScaler:
    accumulator = RobustScalerAccumulator(
        clip=clip,
        scale_floor=scale_floor,
        seed=seed,
        max_per_group=max_per_group,
    )
    accumulator.add_group(
        surface_values, surface_mask, context_values, context_mask
    )
    return accumulator.fit()


def save_scaler(path: str | Path, scaler: RobustScaler) -> str:
    payload = scaler.to_dict()
    payload["scaler_hash"] = scaler.scaler_hash
    return atomic_write_json(Path(path), payload, canonical=True)


def load_scaler(path: str | Path) -> RobustScaler:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return RobustScaler.from_dict(payload)


__all__ = [
    "CONTEXT_CHANNEL_COUNT",
    "SURFACE_CHANNEL_COUNT",
    "RobustScaler",
    "RobustScalerAccumulator",
    "fit_robust_scaler",
    "load_scaler",
    "save_scaler",
]
