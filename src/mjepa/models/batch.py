"""Typed causal ContextBatch/FutureBatch dataset loader for M06 (doc 05)."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..config import config_raw
from ..data.calendar import local_session_date
from ..data.ingest import canonical_store_for_config
from ..data.splits import load_split_samples, write_split_samples
from ..exceptions import ConfigError, RightsError
from ..features.dataset import SURFACE_SHAPE, _fold_feature_dir
from ..features.labels import load_labels
from ..provenance import sha256_file
from ..types import LoadedConfig

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
SURFACE_CHANNELS = 16


def _dt_to_us(value: datetime) -> int:
    utc = value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    delta = utc - EPOCH
    return int((delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds)


@dataclass
class ContextBatch:
    surface: Tensor
    surface_mask: Tensor
    context: Tensor
    context_mask: Tensor
    asset_id: Tensor
    decision_ts: Tensor
    time_mask: Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.surface.ndim != 6 or tuple(self.surface.shape[2:]) != SURFACE_SHAPE:
            raise ValueError("ContextBatch.surface must be [B,L,2,16,8,16]")
        batch, length = int(self.surface.shape[0]), int(self.surface.shape[1])
        if self.surface_mask.shape != self.surface.shape:
            raise ValueError("ContextBatch.surface_mask shape mismatch")
        if self.context.shape != (batch, length, 12):
            raise ValueError("ContextBatch.context must be [B,L,12]")
        if self.context_mask.shape != self.context.shape:
            raise ValueError("ContextBatch.context_mask shape mismatch")
        if self.asset_id.shape != (batch,):
            raise ValueError("ContextBatch.asset_id must be [B]")
        if self.decision_ts.shape != (batch, length):
            raise ValueError("ContextBatch.decision_ts must be [B,L]")
        if self.time_mask.shape != (batch, length):
            raise ValueError("ContextBatch.time_mask must be [B,L]")
        if not bool(torch.isfinite(self.surface).all()) or not bool(
            torch.isfinite(self.context).all()
        ):
            raise ValueError("ContextBatch contains non-finite values")
        if not bool(torch.all(self.surface[~self.surface_mask] == 0.0)):
            raise ValueError("ContextBatch masked surface values must be zero")
        if not bool(torch.all(self.context[~self.context_mask] == 0.0)):
            raise ValueError("ContextBatch masked context values must be zero")
        if not bool(self.time_mask[:, -1].all()):
            raise ValueError("ContextBatch decision time must be valid")


@dataclass
class FutureBatch:
    surface: Tensor
    surface_mask: Tensor
    context: Tensor
    context_mask: Tensor
    asset_id: Tensor
    decision_ts: Tensor
    time_mask: Tensor
    label_valid: Tensor
    horizon_valid: Tensor
    Y_H: Tensor
    R_H: Tensor
    horizon_steps: tuple[int, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.surface.ndim != 6 or tuple(self.surface.shape[2:]) != SURFACE_SHAPE:
            raise ValueError("FutureBatch.surface must be [B,H,2,16,8,16]")
        batch, horizons = int(self.surface.shape[0]), int(self.surface.shape[1])
        if horizons != len(self.horizon_steps):
            raise ValueError("FutureBatch horizon count mismatch")
        if self.surface_mask.shape != self.surface.shape:
            raise ValueError("FutureBatch.surface_mask shape mismatch")
        if self.context.shape != (batch, horizons, 12):
            raise ValueError("FutureBatch.context must be [B,H,12]")
        if self.context_mask.shape != self.context.shape:
            raise ValueError("FutureBatch.context_mask shape mismatch")
        if self.asset_id.shape != (batch,):
            raise ValueError("FutureBatch.asset_id must be [B]")
        if self.decision_ts.shape != (batch, horizons):
            raise ValueError("FutureBatch.decision_ts must be [B,H]")
        if self.time_mask.shape != (batch, horizons):
            raise ValueError("FutureBatch.time_mask must be [B,H]")
        if self.label_valid.shape != (batch, horizons):
            raise ValueError("FutureBatch.label_valid shape mismatch")
        if self.horizon_valid.shape != (batch, horizons):
            raise ValueError("FutureBatch.horizon_valid shape mismatch")
        if self.Y_H.shape != (batch, horizons) or self.R_H.shape != (batch, horizons):
            raise ValueError("FutureBatch target shapes must be [B,H]")
        for name, value in (
            ("surface", self.surface),
            ("context", self.context),
            ("Y_H", self.Y_H),
            ("R_H", self.R_H),
        ):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"FutureBatch.{name} contains non-finite values")
        if not bool(torch.all(self.surface[~self.surface_mask] == 0.0)):
            raise ValueError("FutureBatch masked surface values must be zero")
        if not bool(torch.all(self.context[~self.context_mask] == 0.0)):
            raise ValueError("FutureBatch masked context values must be zero")


@dataclass
class _SampleRecord:
    asset_id: str
    session_date: str
    role: str
    decision_ts: datetime
    feature_path: Path
    decision_us: int
    labels: dict[int, dict[str, Any]]


class JEPADataset:
    """Lazy batched loader with immutable split/label/feature provenance."""

    def __init__(
        self,
        config: LoadedConfig,
        *,
        fold_id: str = "D1",
        synthetic: bool = True,
        roles: Sequence[str] | None = None,
        lookback_steps: int | None = None,
        horizons: Sequence[int] | None = None,
        max_cache_files: int = 32,
    ) -> None:
        if not synthetic:
            raise RightsError("real-data JEPA batches require written rights confirmation")
        raw = config_raw(config)
        data_cfg = raw["data"]
        eval_cfg = raw["evaluation"]
        assert isinstance(data_cfg, Mapping)
        assert isinstance(eval_cfg, Mapping)
        self.config = config
        self.fold_id = fold_id
        self.synthetic = True
        self.lookback_steps = int(
            lookback_steps if lookback_steps is not None else data_cfg["lookback_steps"]
        )
        horizon_source = horizons if horizons is not None else data_cfg["horizon_steps"]
        self.horizons = tuple(int(value) for value in horizon_source)
        if self.lookback_steps < 1 or not self.horizons:
            raise ConfigError("lookback_steps and horizons must be non-empty")
        if any(value < 1 for value in self.horizons):
            raise ConfigError("horizons must be positive")
        try:
            split_loaded = load_split_samples(
                config, fold_id=fold_id, synthetic=synthetic
            )
            split_manifest = dict(split_loaded["manifest"])
            samples = list(split_loaded["samples"])
        except ConfigError:
            store = canonical_store_for_config(
                config, provider="synthetic", synthetic=True, rights_scope_id="synthetic-local"
            )
            result = write_split_samples(
                config, store, fold_id=fold_id, synthetic=synthetic
            )
            split_manifest = json.loads(
                Path(result["manifest_path"]).read_text(encoding="utf-8")
            )
            split_loaded = load_split_samples(
                config, fold_id=fold_id, synthetic=synthetic
            )
            samples = list(split_loaded["samples"])
        labels = load_labels(config, fold_id=fold_id, synthetic=synthetic)
        label_map: dict[tuple[str, int, int], dict[str, Any]] = {}
        for row in labels:
            ts = row.get("decision_ts")
            if isinstance(ts, datetime):
                label_map[
                    (
                        str(row["asset_id"]),
                        _dt_to_us(ts),
                        int(row["horizon_steps"]),
                    )
                ] = row
        selected_roles = (
            {str(role) for role in roles}
            if roles is not None
            else {str(sample.get("role")) for sample in samples}
        )
        assets = sorted({str(sample["asset_id"]) for sample in samples})
        self.asset_vocab = {asset: index for index, asset in enumerate(assets)}
        records: list[_SampleRecord] = []
        feature_root = _fold_feature_dir(config, fold_id, synthetic=True) / "data"
        for sample in samples:
            role = str(sample.get("role"))
            if role not in selected_roles:
                continue
            t = sample.get("t")
            if not isinstance(t, datetime):
                continue
            asset = str(sample["asset_id"])
            session = local_session_date(t).isoformat()
            feature_path = feature_root / asset / f"{session}.npz"
            if not feature_path.is_file():
                raise ConfigError(f"feature file missing for JEPA batch: {feature_path}")
            decision_us = _dt_to_us(t)
            sample_labels = {
                horizon: label_map[(asset, decision_us, horizon)]
                for horizon in self.horizons
                if (asset, decision_us, horizon) in label_map
            }
            records.append(
                _SampleRecord(
                    asset_id=asset,
                    session_date=session,
                    role=role,
                    decision_ts=t,
                    feature_path=feature_path,
                    decision_us=decision_us,
                    labels=sample_labels,
                )
            )
        self.records = records
        self._cache: OrderedDict[Path, tuple[dict[str, np.ndarray], dict[int, int]]] = (
            OrderedDict()
        )
        self.max_cache_files = max(1, int(max_cache_files))
        feature_manifest_path = (
            _fold_feature_dir(config, fold_id, synthetic=True) / "manifest.json"
        )
        feature_manifest = (
            json.loads(feature_manifest_path.read_text(encoding="utf-8"))
            if feature_manifest_path.is_file()
            else {}
        )
        self.metadata: dict[str, Any] = {
            "schema_version": "1.0",
            "fold": fold_id,
            "synthetic": True,
            "rights_scope_id": "synthetic-local",
            "config_sha256": config.sha256,
            "split_sha256": split_manifest.get("split_sha256"),
            "feature_manifest_sha256": (
                sha256_file(feature_manifest_path)
                if feature_manifest_path.is_file()
                else None
            ),
            "feature_sha256": feature_manifest.get("feature_sha256"),
            "feature_version": feature_manifest.get("feature_version"),
            "lookback_steps": self.lookback_steps,
            "horizons": list(self.horizons),
            "roles": sorted(selected_roles),
            "asset_vocab": dict(self.asset_vocab),
            "sample_count": len(records),
            "role_counts": {
                role: sum(1 for record in records if record.role == role)
                for role in sorted(selected_roles)
            },
            "no_overnight_targets": True,
            "target_separate_from_context": True,
        }

    def __len__(self) -> int:
        return len(self.records)

    def _load_file(self, path: Path) -> tuple[dict[str, np.ndarray], dict[int, int]]:
        cached = self._cache.get(path)
        if cached is not None:
            self._cache.move_to_end(path)
            return cached
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        required = {
            "surface",
            "surface_mask",
            "context",
            "context_mask",
            "decision_ts_us",
            "bar_valid",
        }
        missing = sorted(required - set(arrays))
        if missing:
            raise ConfigError(f"feature file missing arrays {missing}: {path}")
        lookup = {int(value): index for index, value in enumerate(arrays["decision_ts_us"])}
        self._cache[path] = (arrays, lookup)
        self._cache.move_to_end(path)
        while len(self._cache) > self.max_cache_files:
            self._cache.popitem(last=False)
        return arrays, lookup

    def sample_info(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        return {
            "index": index,
            "asset_id": record.asset_id,
            "session_date": record.session_date,
            "role": record.role,
            "decision_ts": record.decision_ts.isoformat(),
            "decision_us": record.decision_us,
            "feature_path": str(record.feature_path),
        }

    def load_batch(self, indices: Sequence[int]) -> tuple[ContextBatch, FutureBatch]:
        if not indices:
            raise ValueError("batch indices must be non-empty")
        context_surfaces: list[np.ndarray] = []
        context_masks: list[np.ndarray] = []
        context_values: list[np.ndarray] = []
        context_masks_ctx: list[np.ndarray] = []
        context_asset_ids: list[int] = []
        context_times: list[np.ndarray] = []
        context_time_mask: list[np.ndarray] = []
        future_surfaces: list[np.ndarray] = []
        future_masks: list[np.ndarray] = []
        future_context: list[np.ndarray] = []
        future_context_mask: list[np.ndarray] = []
        future_times: list[np.ndarray] = []
        future_time_mask: list[np.ndarray] = []
        label_valid_rows: list[np.ndarray] = []
        horizon_valid_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        r_rows: list[np.ndarray] = []
        asset_names: list[str] = []
        sessions: list[str] = []

        for raw_index in indices:
            index = int(raw_index)
            if index < 0 or index >= len(self.records):
                raise IndexError(f"sample index out of range: {index}")
            record = self.records[index]
            arrays, lookup = self._load_file(record.feature_path)
            decision_us = np.asarray(arrays["decision_ts_us"], dtype=np.int64)
            index_in_file = lookup.get(record.decision_us)
            if index_in_file is None:
                raise ConfigError(
                    f"decision timestamp missing in feature file: {record.feature_path}"
                )
            start = index_in_file - (self.lookback_steps - 1)
            if start < 0:
                raise ConfigError("context window precedes feature session start")
            end = index_in_file + 1
            surface = np.asarray(arrays["surface"][start:end], dtype=np.float32)
            surface_mask = np.asarray(arrays["surface_mask"][start:end], dtype=bool)
            context = np.asarray(arrays["context"][start:end], dtype=np.float32)
            context_mask = np.asarray(arrays["context_mask"][start:end], dtype=bool)
            if surface.shape[0] != self.lookback_steps:
                raise ConfigError("context window length mismatch")
            surface = np.where(surface_mask, surface, 0.0).astype(np.float32)
            context = np.where(context_mask, context, 0.0).astype(np.float32)
            bar_valid = np.asarray(arrays["bar_valid"][start:end], dtype=bool)
            any_data = context_mask.any(axis=-1) | surface_mask.reshape(
                self.lookback_steps, -1
            ).any(axis=-1)
            time_valid = bar_valid & any_data
            context_surfaces.append(surface)
            context_masks.append(surface_mask)
            context_values.append(context)
            context_masks_ctx.append(context_mask)
            context_asset_ids.append(self.asset_vocab.get(record.asset_id, -1))
            context_times.append(decision_us[start:end])
            context_time_mask.append(time_valid)
            asset_names.append(record.asset_id)
            sessions.append(record.session_date)

            future_surface = np.zeros(
                (len(self.horizons), *SURFACE_SHAPE), dtype=np.float32
            )
            future_surface_mask = np.zeros(
                (len(self.horizons), *SURFACE_SHAPE), dtype=bool
            )
            future_ctx = np.zeros((len(self.horizons), 12), dtype=np.float32)
            future_ctx_mask = np.zeros((len(self.horizons), 12), dtype=bool)
            fut_times = np.zeros((len(self.horizons),), dtype=np.int64)
            fut_time_mask = np.zeros((len(self.horizons),), dtype=bool)
            lbl_valid = np.zeros((len(self.horizons),), dtype=bool)
            h_valid = np.zeros((len(self.horizons),), dtype=bool)
            y_values = np.zeros((len(self.horizons),), dtype=np.float64)
            r_values = np.zeros((len(self.horizons),), dtype=np.float64)
            for h_index, horizon in enumerate(self.horizons):
                target_index = index_in_file + horizon
                label = record.labels.get(horizon)
                label_ok = False
                if label is not None:
                    y_value = label.get("Y_H")
                    r_value = label.get("R_H")
                    if (
                        bool(label.get("valid"))
                        and isinstance(y_value, (int, float))
                        and not isinstance(y_value, bool)
                        and isinstance(r_value, (int, float))
                        and not isinstance(r_value, bool)
                        and np.isfinite(float(y_value))
                        and np.isfinite(float(r_value))
                    ):
                        label_ok = True
                        y_values[h_index] = float(y_value)
                        r_values[h_index] = float(r_value)
                lbl_valid[h_index] = label_ok
                if target_index >= len(decision_us):
                    continue
                f_surface = np.asarray(
                    arrays["surface"][target_index], dtype=np.float32
                )
                f_mask = np.asarray(arrays["surface_mask"][target_index], dtype=bool)
                f_ctx = np.asarray(arrays["context"][target_index], dtype=np.float32)
                f_ctx_mask = np.asarray(
                    arrays["context_mask"][target_index], dtype=bool
                )
                f_surface = np.where(f_mask, f_surface, 0.0).astype(np.float32)
                f_ctx = np.where(f_ctx_mask, f_ctx, 0.0).astype(np.float32)
                f_valid = bool(arrays["bar_valid"][target_index]) and bool(
                    f_ctx_mask.any() or f_mask.any()
                )
                future_surface[h_index] = f_surface
                future_surface_mask[h_index] = f_mask
                future_ctx[h_index] = f_ctx
                future_ctx_mask[h_index] = f_ctx_mask
                fut_times[h_index] = int(decision_us[target_index])
                fut_time_mask[h_index] = f_valid
                h_valid[h_index] = label_ok and f_valid
            future_surfaces.append(future_surface)
            future_masks.append(future_surface_mask)
            future_context.append(future_ctx)
            future_context_mask.append(future_ctx_mask)
            future_times.append(fut_times)
            future_time_mask.append(fut_time_mask)
            label_valid_rows.append(lbl_valid)
            horizon_valid_rows.append(h_valid)
            y_rows.append(y_values)
            r_rows.append(r_values)

        context_batch = ContextBatch(
            surface=torch.from_numpy(np.stack(context_surfaces, axis=0)),
            surface_mask=torch.from_numpy(np.stack(context_masks, axis=0)),
            context=torch.from_numpy(np.stack(context_values, axis=0)),
            context_mask=torch.from_numpy(np.stack(context_masks_ctx, axis=0)),
            asset_id=torch.tensor(context_asset_ids, dtype=torch.long),
            decision_ts=torch.from_numpy(np.stack(context_times, axis=0)),
            time_mask=torch.from_numpy(np.stack(context_time_mask, axis=0)),
            metadata={"asset_names": asset_names, "sessions": sessions},
        )
        future_batch = FutureBatch(
            surface=torch.from_numpy(np.stack(future_surfaces, axis=0)),
            surface_mask=torch.from_numpy(np.stack(future_masks, axis=0)),
            context=torch.from_numpy(np.stack(future_context, axis=0)),
            context_mask=torch.from_numpy(np.stack(future_context_mask, axis=0)),
            asset_id=torch.tensor(context_asset_ids, dtype=torch.long),
            decision_ts=torch.from_numpy(np.stack(future_times, axis=0)),
            time_mask=torch.from_numpy(np.stack(future_time_mask, axis=0)),
            label_valid=torch.from_numpy(np.stack(label_valid_rows, axis=0)),
            horizon_valid=torch.from_numpy(np.stack(horizon_valid_rows, axis=0)),
            Y_H=torch.from_numpy(np.stack(y_rows, axis=0).astype(np.float32)),
            R_H=torch.from_numpy(np.stack(r_rows, axis=0).astype(np.float32)),
            horizon_steps=self.horizons,
            metadata={"asset_names": asset_names, "sessions": sessions},
        )
        context_batch.validate()
        future_batch.validate()
        return context_batch, future_batch

    def collate(self, indices: Sequence[int]) -> tuple[ContextBatch, FutureBatch]:
        return self.load_batch(indices)

    def __getitem__(self, index: int) -> tuple[ContextBatch, FutureBatch]:
        return self.load_batch([int(index)])


def load_jepa_dataset(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
    roles: Sequence[str] | None = None,
    lookback_steps: int | None = None,
    horizons: Sequence[int] | None = None,
    max_cache_files: int = 32,
) -> JEPADataset:
    return JEPADataset(
        config,
        fold_id=fold_id,
        synthetic=synthetic,
        roles=roles,
        lookback_steps=lookback_steps,
        horizons=horizons,
        max_cache_files=max_cache_files,
    )


__all__ = [
    "ContextBatch",
    "FutureBatch",
    "JEPADataset",
    "SURFACE_CHANNELS",
    "load_jepa_dataset",
]
