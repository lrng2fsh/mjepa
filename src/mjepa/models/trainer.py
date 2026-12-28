"""Deterministic CPU/GPU trainers, checkpoints, head fitting and model audit (M06)."""

from __future__ import annotations

import math
import os
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

from ..config import config_raw
from ..exceptions import BudgetError, ConfigError, MjepaRuntimeError, RightsError
from ..provenance import atomic_write_json, canonical_json_sha256, sha256_file
from ..types import LoadedConfig
from .batch import ContextBatch, FutureBatch, JEPADataset, load_jepa_dataset
from .collapse import collapse_detector
from .controls import run_synthetic_probe_control
from .ema import ema_update_on_success
from .heads import QuantileHead, pinball_loss_from_dict
from .jepa import JEPA, SupervisedB3, jepa_config_from_loaded

__all__ = [
    "DeterministicBatchSampler",
    "SupervisedB3",
    "audit_jepa",
    "fit_primary_head",
    "learning_rate_at",
    "resolve_device",
    "train_jepa",
    "train_supervised",
]


def resolve_device(requested: str) -> torch.device:
    name = str(requested).lower()
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not bool(torch.cuda.is_available()):
            raise ConfigError("device cuda requested but torch.cuda is unavailable")
        return torch.device("cuda")
    if name == "mps":
        if not bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise ConfigError("device mps requested but unavailable")
        return torch.device("mps")
    raise ConfigError(f"unsupported device: {requested}")


def learning_rate_at(
    step: int,
    max_steps: int,
    *,
    base_lr: float = 0.0003,
    end_lr: float = 0.00003,
    warmup_fraction: float = 0.05,
) -> float:
    """5% linear warmup then cosine decay from base_lr to end_lr."""

    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if step < 0:
        raise ValueError("step must be non-negative")
    if not (0.0 < warmup_fraction < 1.0):
        raise ValueError("warmup_fraction must be in (0,1)")
    if base_lr <= 0.0 or end_lr <= 0.0:
        raise ValueError("learning rates must be positive")
    warmup_steps = max(1, int(round(max_steps * warmup_fraction)))
    current = min(int(step), max_steps - 1)
    if current < warmup_steps:
        return float(base_lr * (current + 1) / warmup_steps)
    remaining = max_steps - warmup_steps
    if remaining <= 0:
        return float(base_lr)
    progress = min(1.0, max(0.0, (current - warmup_steps) / float(remaining)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(end_lr + (base_lr - end_lr) * cosine)


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


class DeterministicBatchSampler:
    """Seeded epoch sampler with resumable numpy RNG/order state."""

    def __init__(
        self,
        n_samples: int,
        *,
        batch_size: int,
        accum_steps: int,
        seed: int,
    ) -> None:
        if n_samples < 1:
            raise ConfigError("dataset has no samples")
        if batch_size < 1 or accum_steps < 1:
            raise ConfigError("batch_size and accum_steps must be positive")
        self.n_samples = int(n_samples)
        self.batch_size = min(int(batch_size), self.n_samples)
        self.accum_steps = int(accum_steps)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.epoch = 0
        self.order = self.rng.permutation(self.n_samples)
        self.cursor = 0

    def _new_epoch(self) -> None:
        self.epoch += 1
        self.order = self.rng.permutation(self.n_samples)
        self.cursor = 0

    def next_microbatch(self) -> list[int]:
        collected: list[int] = []
        while len(collected) < self.batch_size:
            if self.cursor >= self.n_samples:
                self._new_epoch()
            take = min(self.batch_size - len(collected), self.n_samples - self.cursor)
            collected.extend(
                int(value)
                for value in self.order[self.cursor : self.cursor + take].tolist()
            )
            self.cursor += take
        return collected

    def next_optimizer_step(self) -> list[list[int]]:
        return [self.next_microbatch() for _ in range(self.accum_steps)]

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "batch_size": self.batch_size,
            "accum_steps": self.accum_steps,
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "epoch": self.epoch,
            "order": self.order.tolist(),
            "cursor": self.cursor,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if int(state["n_samples"]) != self.n_samples:
            raise ConfigError("checkpoint sampler n_samples mismatch")
        self.batch_size = int(state["batch_size"])
        self.accum_steps = int(state["accum_steps"])
        self.seed = int(state["seed"])
        self.rng = np.random.default_rng(self.seed)
        self.rng.bit_generator.state = state["rng_state"]
        self.epoch = int(state["epoch"])
        self.order = np.asarray(state["order"], dtype=np.int64)
        self.cursor = int(state["cursor"])


def _move_context(batch: ContextBatch, device: torch.device) -> ContextBatch:
    return replace(
        batch,
        surface=batch.surface.to(device),
        surface_mask=batch.surface_mask.to(device),
        context=batch.context.to(device),
        context_mask=batch.context_mask.to(device),
        asset_id=batch.asset_id.to(device),
        decision_ts=batch.decision_ts.to(device),
        time_mask=batch.time_mask.to(device),
    )


def _move_future(batch: FutureBatch, device: torch.device) -> FutureBatch:
    return replace(
        batch,
        surface=batch.surface.to(device),
        surface_mask=batch.surface_mask.to(device),
        context=batch.context.to(device),
        context_mask=batch.context_mask.to(device),
        asset_id=batch.asset_id.to(device),
        decision_ts=batch.decision_ts.to(device),
        time_mask=batch.time_mask.to(device),
        label_valid=batch.label_valid.to(device),
        horizon_valid=batch.horizon_valid.to(device),
        Y_H=batch.Y_H.to(device),
        R_H=batch.R_H.to(device),
    )


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(payload), tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return sha256_file(path)


def _artifact_dir(config: LoadedConfig, fold_id: str, model_kind: str) -> Path:
    return config.artifact_dir / f"{fold_id}_{model_kind}_synthetic"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _train_config(config: LoadedConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = config_raw(config)
    train_cfg = raw["train"]
    model_cfg = raw["model"]
    assert isinstance(train_cfg, Mapping)
    assert isinstance(model_cfg, Mapping)
    return dict(train_cfg), dict(model_cfg)


def _check_budget(
    config: LoadedConfig, steps: int, batch_size: int, accum_steps: int, n_samples: int
) -> None:
    train_cfg, _ = _train_config(config)
    max_steps = int(train_cfg["max_steps"])
    max_epochs = int(train_cfg["max_epochs"])
    if steps < 1:
        raise ConfigError("steps must be positive")
    if steps > max_steps:
        raise BudgetError(f"requested steps {steps} exceed config max_steps {max_steps}")
    samples_per_step = batch_size * accum_steps
    epochs = (steps * samples_per_step) / max(1, n_samples)
    if epochs > float(max_epochs):
        raise BudgetError(
            f"requested schedule needs {epochs:.2f} epochs > max_epochs {max_epochs}"
        )
    limits = config.raw["limits"]
    assert isinstance(limits, Mapping)
    if float(limits["approved_spend_usd"]) < 0.0:
        raise BudgetError("negative spend limit")


def _infer_head_features(
    model: JEPA, context: ContextBatch
) -> tuple[Tensor, Tensor]:
    encoded = model.encode_context(
        context.surface,
        context.surface_mask,
        context.context,
        context.context_mask,
        asset_id=context.asset_id,
        time_mask=context.time_mask,
    )
    h_t = encoded["h_t"]
    prediction = model.predict_latent(h_t)
    return h_t, prediction


def fit_primary_head(
    model: JEPA,
    dataset: JEPADataset,
    *,
    steps: int = 20,
    device: torch.device | str = "cpu",
    seed: int = 42,
    batch_size: int = 8,
    output_dir: str | Path | None = None,
) -> tuple[QuantileHead, dict[str, Any]]:
    device_obj = resolve_device(str(device))
    head = QuantileHead(256, model.config.encoder.d_model).to(device_obj)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0)
    sampler = DeterministicBatchSampler(
        len(dataset), batch_size=batch_size, accum_steps=1, seed=int(seed)
    )
    model.eval()
    head.train()
    losses: list[float] = []
    for _ in range(max(1, int(steps))):
        indices = sampler.next_microbatch()
        context, future = dataset.load_batch(indices)
        context = _move_context(context, device_obj)
        future = _move_future(future, device_obj)
        with torch.no_grad():
            h_t, prediction = _infer_head_features(model, context)
            horizons = len(model.config.horizon_steps)
            expanded = h_t.unsqueeze(1).expand(-1, horizons, -1)
            features = torch.cat([expanded, prediction], dim=-1)
        quantiles = head(features)
        loss = pinball_loss_from_dict(
            quantiles, future.Y_H, mask=future.horizon_valid
        )
        if not bool(torch.isfinite(loss)):
            raise MjepaRuntimeError("non-finite primary head loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    head_dir = (
        Path(output_dir)
        if output_dir is not None
        else _artifact_dir(dataset.config, dataset.fold_id, "jepa")
    )
    state_path = head_dir / "head.pt"
    digest = _atomic_torch_save(
        state_path,
        {
            "schema_version": "1.0",
            "model_type": "quantile_head",
            "input_dim": 256,
            "hidden_dim": model.config.encoder.d_model,
            "state_dict": head.state_dict(),
            "steps": int(steps),
            "seed": int(seed),
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
        },
    )
    return head, {
        "path": str(state_path),
        "sha256": digest,
        "steps": int(steps),
        "seed": int(seed),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "all_finite": all(np.isfinite(value) for value in losses),
    }


def _save_checkpoint_payload(
    *,
    model_kind: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    sampler: DeterministicBatchSampler,
    step: int,
    max_steps: int,
    seed: int,
    config_sha256: str,
    dataset_metadata: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "model_kind": model_kind,
        "step": int(step),
        "max_steps": int(max_steps),
        "seed": int(seed),
        "config_sha256": config_sha256,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "sampler_state": sampler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "dataset_metadata": dict(dataset_metadata),
        "history": list(history),
        **dict(extra or {}),
    }


def _require_matching_dataset_metadata(
    checkpoint: Mapping[str, Any], dataset_metadata: Mapping[str, Any]
) -> None:
    if checkpoint.get("dataset_metadata") != dict(dataset_metadata):
        raise ConfigError("checkpoint dataset metadata mismatch")


def train_jepa(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
    steps: int = 200,
    device: str = "cpu",
    seed: int | None = None,
    resume: bool = False,
    stop_after: int | None = None,
    head_steps: int = 20,
    checkpoint_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data JEPA training requires written rights confirmation")
    requested_device = str(device).lower()
    device_obj = resolve_device(requested_device)
    train_cfg, model_cfg = _train_config(config)
    seed_value = int(train_cfg["final_seed"] if seed is None else seed)
    batch_size = int(train_cfg["batch_size"])
    accum_steps = int(train_cfg["accum_steps"])
    jepa_config = jepa_config_from_loaded(config)
    dataset = load_jepa_dataset(
        config, fold_id=fold_id, synthetic=True, roles=("train",)
    )
    _check_budget(config, steps, batch_size, accum_steps, len(dataset))
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else _artifact_dir(config, fold_id, "jepa")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else out_dir / "checkpoint.pt"
    )
    torch.manual_seed(seed_value)
    np.random.seed(seed_value % (2**32))
    model = JEPA(jepa_config).to(device_obj)
    params = model.parameter_report()
    max_parameters = int(model_cfg["max_parameters"])
    if params["total"] > max_parameters:
        raise ConfigError(
            f"online+target parameter count {params['total']} exceeds "
            f"max_parameters {max_parameters}"
        )
    if int(params["trainable"]) != int(params["online"]):
        raise ConfigError("target parameters must not be trainable")
    optimizer = torch.optim.AdamW(
        model.online_parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    sampler = DeterministicBatchSampler(
        len(dataset),
        batch_size=batch_size,
        accum_steps=accum_steps,
        seed=seed_value,
    )
    history: list[dict[str, Any]] = []
    start_step = 0
    if resume:
        if not ckpt_path.is_file():
            raise ConfigError(f"resume requested but checkpoint missing: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location=device_obj, weights_only=False)
        if payload.get("model_kind") != "jepa":
            raise ConfigError("checkpoint is not a JEPA checkpoint")
        if int(payload.get("max_steps", -1)) != int(steps):
            raise ConfigError(
                "checkpoint max_steps differs from requested steps; use the original schedule"
            )
        if payload.get("config_sha256") != config.sha256:
            raise ConfigError("checkpoint config hash mismatch")
        _require_matching_dataset_metadata(payload, dataset.metadata)
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        sampler.load_state_dict(payload["sampler_state"])
        torch.set_rng_state(payload["torch_rng_state"])
        start_step = int(payload["step"])
        history = list(payload.get("history", []))
        if start_step > int(steps):
            raise ConfigError("checkpoint step exceeds requested steps")
    target_steps = int(steps) if stop_after is None else min(int(steps), int(stop_after))
    if target_steps < start_step:
        raise ConfigError("stop_after is below checkpoint step")
    tracemalloc.start()
    start_time = time.perf_counter()
    model.train()
    for step in range(start_step, target_steps):
        lr = learning_rate_at(
            step,
            steps,
            base_lr=float(train_cfg["learning_rate"]),
            end_lr=float(train_cfg["learning_rate_end"]),
            warmup_fraction=float(train_cfg["warmup_fraction"]),
        )
        _set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)
        step_totals = {"loss": 0.0, "prediction": 0.0, "variance": 0.0, "covariance": 0.0}
        valid_horizons = 0
        valid_samples = 0
        regularizer_skipped = False
        for _ in range(accum_steps):
            indices = sampler.next_microbatch()
            context, future = dataset.load_batch(indices)
            context = _move_context(context, device_obj)
            future = _move_future(future, device_obj)
            encoded = model.forward_context(
                context.surface,
                context.surface_mask,
                context.context,
                context.context_mask,
                asset_id=context.asset_id,
                time_mask=context.time_mask,
            )
            prediction = encoded["prediction"]
            h_t = encoded["h_t"]
            target = model.encode_target(
                future.surface,
                future.surface_mask,
                future.context,
                future.context_mask,
                asset_id=future.asset_id,
                horizon_valid=future.horizon_valid,
            )
            loss_parts = model.jepa_loss(
                prediction,
                target,
                future.horizon_valid,
                h_t,
            )
            loss = cast(Tensor, loss_parts["total"])
            if not bool(torch.isfinite(loss)):
                raise MjepaRuntimeError("non-finite JEPA loss; stopping")
            (loss / float(accum_steps)).backward()  # type: ignore[no-untyped-call]
            step_totals["loss"] += float(loss.item()) / float(accum_steps)
            for key in ("prediction", "variance", "covariance"):
                value = loss_parts[key]
                step_totals[key] += float(value.item()) / float(accum_steps)
            valid_horizons += int(loss_parts["valid_horizons"])
            valid_samples += int(loss_parts["valid_samples"])
            regularizer_skipped = regularizer_skipped or bool(
                loss_parts["regularizer_skipped"]
            )
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.online_parameters(), float(train_cfg["gradient_clip"])
            ).item()
        )
        grad_finite = all(
            bool(torch.isfinite(p.grad).all())
            for p in model.online_parameters()
            if p.grad is not None
        )
        skipped = not (math.isfinite(grad_norm) and grad_finite)
        if not skipped:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        ema_info = ema_update_on_success(
            model.target.snapshot,
            model.online,
            successful=not skipped,
            step=step + 1,
            max_steps=steps,
            start=float(model_cfg["ema_start"]),
            end=float(model_cfg["ema_end"]),
        )
        model.target.eval()
        history.append(
            {
                "step": int(step + 1),
                "lr": lr,
                "loss": step_totals["loss"],
                "prediction": step_totals["prediction"],
                "variance": step_totals["variance"],
                "covariance": step_totals["covariance"],
                "grad_norm": grad_norm,
                "skipped": skipped,
                "valid_horizons": valid_horizons,
                "valid_samples": valid_samples,
                "regularizer_skipped": regularizer_skipped,
                "ema_decay": ema_info["decay"],
                "ema_updated": bool(ema_info["updated"]),
                "ema_max_change": ema_info["max_parameter_change"],
            }
        )
        if not all(
            math.isfinite(value)
            for value in (
                step_totals["loss"],
                step_totals["prediction"],
                step_totals["variance"],
                step_totals["covariance"],
                grad_norm,
            )
        ):
            raise MjepaRuntimeError("non-finite training diagnostic; stopping")

    elapsed = time.perf_counter() - start_time
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del current_mem
    checkpoint_payload = _save_checkpoint_payload(
        model_kind="jepa",
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        step=target_steps,
        max_steps=steps,
        seed=seed_value,
        config_sha256=config.sha256,
        dataset_metadata=dataset.metadata,
        history=history,
        extra={"param_report": params},
    )
    checkpoint_sha = _atomic_torch_save(ckpt_path, checkpoint_payload)
    head_info: dict[str, Any] | None = None
    if target_steps >= int(steps):
        _, head_info = fit_primary_head(
            model,
            dataset,
            steps=int(head_steps),
            device=device_obj,
            seed=seed_value + 17,
            output_dir=out_dir,
        )
        model.train()
    last = history[-1] if history else None
    samples_seen = max(0, target_steps - start_step) * batch_size * accum_steps
    manifest = {
        "schema_version": "1.0",
        "status": "trained" if target_steps >= int(steps) else "checkpointed",
        "model_type": "jepa",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "scientific_pass": False,
        "config_sha256": config.sha256,
        "seed": seed_value,
        "device": str(device_obj),
        "requested_device": requested_device,
        "steps": int(target_steps),
        "max_steps": int(steps),
        "batch_size": batch_size,
        "accum_steps": accum_steps,
        "params": params,
        "dataset": dataset.metadata,
        "losses": {
            "first": history[0]["loss"] if history else None,
            "last": last["loss"] if last else None,
            "min": min(item["loss"] for item in history) if history else None,
            "max": max(item["loss"] for item in history) if history else None,
            "all_finite": all(
                all(
                    math.isfinite(float(item[key]))
                    for key in ("loss", "prediction", "variance", "covariance")
                )
                for item in history
            ),
            "regularizer_skipped_steps": sum(
                1 for item in history if item["regularizer_skipped"]
            ),
            "skipped_steps": sum(1 for item in history if item["skipped"]),
        },
        "ema_last": last["ema_decay"] if last else None,
        "target_ema_max_parameter_change": (
            last["ema_max_change"] if last else None
        ),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_step": int(target_steps),
        "head": head_info,
        "elapsed_seconds": elapsed,
        "samples_per_second": (
            float(samples_seen) / elapsed if elapsed > 0.0 else None
        ),
        "peak_python_bytes": int(peak_mem),
        "peak_memory_bytes": int(peak_mem),
        "notes": [
            "online+target parameter count reported; target frozen and excluded from optimizer",
            "target EMA updated only after successful optimizer steps",
            "synthetic CPU smoke; synthetic results do not qualify G2",
        ],
    }
    manifest_dir = out_dir
    manifest_path = manifest_dir / "train_manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        **manifest,
        "manifest_path": str(manifest_path),
        "elapsed_seconds": elapsed,
    }


def _calibration_check(
    config: LoadedConfig,
    *,
    fold_id: str,
    model: SupervisedB3,
    device: torch.device,
    seed: int,
    max_samples: int = 128,
) -> dict[str, Any]:
    try:
        dataset = load_jepa_dataset(
            config, fold_id=fold_id, synthetic=True, roles=("calibration",)
        )
    except ConfigError:
        return {"calibrated": False, "reason": "calibration_split_unavailable"}
    if len(dataset) == 0:
        return {"calibrated": False, "reason": "empty_calibration_split"}
    indices = list(range(min(max_samples, len(dataset))))
    batch_size = min(16, len(indices))
    pred_arrays: dict[str, list[np.ndarray]] = {"q10": [], "q50": [], "q90": []}
    target_arrays: list[np.ndarray] = []
    valid_arrays: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            context, future = dataset.load_batch(chunk)
            context = _move_context(context, device)
            future = _move_future(future, device)
            output = model.forward_context(
                context.surface,
                context.surface_mask,
                context.context,
                context.context_mask,
                asset_id=context.asset_id,
                time_mask=context.time_mask,
            )
            quantiles = output["quantiles"]
            for key in ("q10", "q50", "q90"):
                pred_arrays[key].append(
                    cast(Tensor, quantiles[key]).detach().cpu().numpy().reshape(-1)
                )
            target_arrays.append(future.Y_H.detach().cpu().numpy().reshape(-1))
            valid_arrays.append(
                future.horizon_valid.detach().cpu().numpy().reshape(-1)
            )
    target = np.concatenate(target_arrays)
    valid = np.concatenate(valid_arrays).astype(bool)
    predictions = {
        key: np.concatenate(values)
        for key, values in pred_arrays.items()
    }
    if not np.any(valid):
        return {"calibrated": False, "reason": "no_valid_calibration_rows"}
    y_valid = target[valid]
    pred_valid = {key: values[valid] for key, values in predictions.items()}
    losses = []
    for quantile, key in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90")):
        error = y_valid - pred_valid[key]
        losses.append(
            float(np.mean(np.maximum(quantile * error, (quantile - 1.0) * error)))
        )
    corrections = {}
    for quantile, key in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90")):
        corrections[str(quantile)] = float(
            np.quantile(y_valid - pred_valid[key], quantile, method="linear")
        )
    return {
        "calibrated": True,
        "reason": None,
        "rows": int(y_valid.size),
        "pinball_mean": float(np.mean(losses)),
        "pinball_by_quantile": {
            "0.1": losses[0],
            "0.5": losses[1],
            "0.9": losses[2],
        },
        "corrections": corrections,
        "coverage_q10_q90": float(
            np.mean(
                (y_valid >= pred_valid["q10"]) & (y_valid <= pred_valid["q90"])
            )
        ),
        "seed": int(seed),
    }


def train_supervised(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
    steps: int = 200,
    device: str = "cpu",
    seed: int | None = None,
    resume: bool = False,
    stop_after: int | None = None,
    checkpoint_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data supervised B3 training requires written rights confirmation")
    requested_device = str(device).lower()
    device_obj = resolve_device(requested_device)
    train_cfg, model_cfg = _train_config(config)
    seed_value = int(train_cfg["final_seed"] if seed is None else seed)
    batch_size = int(train_cfg["batch_size"])
    accum_steps = int(train_cfg["accum_steps"])
    jepa_config = jepa_config_from_loaded(config)
    dataset = load_jepa_dataset(
        config, fold_id=fold_id, synthetic=True, roles=("train",)
    )
    _check_budget(config, steps, batch_size, accum_steps, len(dataset))
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else _artifact_dir(config, fold_id, "supervised")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else out_dir / "checkpoint.pt"
    )
    torch.manual_seed(seed_value)
    np.random.seed(seed_value % (2**32))
    model = SupervisedB3(jepa_config).to(device_obj)
    params = model.parameter_report()
    if params["total"] > int(model_cfg["max_parameters"]):
        raise ConfigError("B3 parameter count exceeds max_parameters")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    sampler = DeterministicBatchSampler(
        len(dataset),
        batch_size=batch_size,
        accum_steps=accum_steps,
        seed=seed_value,
    )
    history: list[dict[str, Any]] = []
    start_step = 0
    if resume:
        if not ckpt_path.is_file():
            raise ConfigError(f"resume requested but checkpoint missing: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location=device_obj, weights_only=False)
        if payload.get("model_kind") != "supervised":
            raise ConfigError("checkpoint is not a supervised checkpoint")
        if int(payload.get("max_steps", -1)) != int(steps):
            raise ConfigError(
                "checkpoint max_steps differs from requested steps; use the original schedule"
            )
        if payload.get("config_sha256") != config.sha256:
            raise ConfigError("checkpoint config hash mismatch")
        _require_matching_dataset_metadata(payload, dataset.metadata)
        model.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        sampler.load_state_dict(payload["sampler_state"])
        torch.set_rng_state(payload["torch_rng_state"])
        start_step = int(payload["step"])
        history = list(payload.get("history", []))
        if start_step > int(steps):
            raise ConfigError("checkpoint step exceeds requested steps")
    target_steps = int(steps) if stop_after is None else min(int(steps), int(stop_after))
    if target_steps < start_step:
        raise ConfigError("stop_after is below checkpoint step")
    tracemalloc.start()
    start_time = time.perf_counter()
    model.train()
    for step in range(start_step, target_steps):
        lr = learning_rate_at(
            step,
            steps,
            base_lr=float(train_cfg["learning_rate"]),
            end_lr=float(train_cfg["learning_rate_end"]),
            warmup_fraction=float(train_cfg["warmup_fraction"]),
        )
        _set_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        valid_horizons = 0
        for _ in range(accum_steps):
            indices = sampler.next_microbatch()
            context, future = dataset.load_batch(indices)
            context = _move_context(context, device_obj)
            future = _move_future(future, device_obj)
            output = model.forward_context(
                context.surface,
                context.surface_mask,
                context.context,
                context.context_mask,
                asset_id=context.asset_id,
                time_mask=context.time_mask,
            )
            quantiles = output["quantiles"]
            loss = pinball_loss_from_dict(
                quantiles, future.Y_H, mask=future.horizon_valid
            )
            if not bool(torch.isfinite(loss)):
                raise MjepaRuntimeError("non-finite supervised B3 loss; stopping")
            (loss / float(accum_steps)).backward()  # type: ignore[no-untyped-call]
            step_loss += float(loss.item()) / float(accum_steps)
            valid_horizons += int(
                future.horizon_valid.to(dtype=torch.bool).sum().item()
            )
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(train_cfg["gradient_clip"])
            ).item()
        )
        grad_finite = all(
            bool(torch.isfinite(p.grad).all())
            for p in model.parameters()
            if p.grad is not None
        )
        skipped = not (math.isfinite(grad_norm) and grad_finite)
        if not skipped:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if not math.isfinite(step_loss) or not math.isfinite(grad_norm):
            raise MjepaRuntimeError("non-finite supervised training diagnostic; stopping")
        history.append(
            {
                "step": int(step + 1),
                "lr": lr,
                "loss": step_loss,
                "grad_norm": grad_norm,
                "skipped": skipped,
                "valid_horizons": valid_horizons,
            }
        )
    elapsed = time.perf_counter() - start_time
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    checkpoint_payload = _save_checkpoint_payload(
        model_kind="supervised",
        model=model,
        optimizer=optimizer,
        sampler=sampler,
        step=target_steps,
        max_steps=steps,
        seed=seed_value,
        config_sha256=config.sha256,
        dataset_metadata=dataset.metadata,
        history=history,
        extra={"param_report": params},
    )
    checkpoint_sha = _atomic_torch_save(ckpt_path, checkpoint_payload)
    calibration: dict[str, Any] | None = None
    if target_steps >= int(steps):
        calibration = _calibration_check(
            config,
            fold_id=fold_id,
            model=model,
            device=device_obj,
            seed=seed_value,
        )
    last = history[-1] if history else None
    samples_seen = max(0, target_steps - start_step) * batch_size * accum_steps
    manifest = {
        "schema_version": "1.0",
        "status": "trained" if target_steps >= int(steps) else "checkpointed",
        "model_type": "supervised_b3",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "scientific_pass": False,
        "config_sha256": config.sha256,
        "seed": seed_value,
        "device": str(device_obj),
        "requested_device": requested_device,
        "steps": int(target_steps),
        "max_steps": int(steps),
        "batch_size": batch_size,
        "accum_steps": accum_steps,
        "params": params,
        "dataset": dataset.metadata,
        "losses": {
            "first": history[0]["loss"] if history else None,
            "last": last["loss"] if last else None,
            "min": min(item["loss"] for item in history) if history else None,
            "max": max(item["loss"] for item in history) if history else None,
            "all_finite": all(math.isfinite(float(item["loss"])) for item in history),
            "skipped_steps": sum(1 for item in history if item["skipped"]),
        },
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_step": int(target_steps),
        "calibration": calibration,
        "elapsed_seconds": elapsed,
        "samples_per_second": (
            float(samples_seen) / elapsed if elapsed > 0.0 else None
        ),
        "peak_python_bytes": int(peak_mem),
        "peak_memory_bytes": int(peak_mem),
        "notes": [
            "B3 same geometry trained directly with pinball loss on labels",
            "calibration block not used for optimization; synthetic smoke only",
        ],
    }
    manifest_path = out_dir / "train_manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        **manifest,
        "manifest_path": str(manifest_path),
        "elapsed_seconds": elapsed,
    }


def _stratified_indices(
    dataset: JEPADataset, *, max_samples: int = 512
) -> list[int]:
    grouped: dict[str, list[int]] = {}
    for index in range(len(dataset)):
        record = dataset.records[index]
        grouped.setdefault(record.session_date, []).append(index)
    selected: list[int] = []
    sessions = sorted(grouped)
    if not sessions:
        return selected
    per_session = max(1, math.ceil(max_samples / float(len(sessions))))
    for session in sessions:
        indices = grouped[session]
        take = min(per_session, len(indices))
        if take == 0:
            continue
        positions = np.linspace(0, len(indices) - 1, num=take, dtype=int)
        selected.extend(indices[int(position)] for position in positions)
        if len(selected) >= max_samples:
            break
    return selected[:max_samples]


def audit_jepa(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
    device: str = "cpu",
    max_audit_samples: int = 512,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data model audit requires written rights confirmation")
    device_obj = resolve_device(str(device).lower())
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else _artifact_dir(config, fold_id, "jepa")
    )
    ckpt_path = out_dir / "checkpoint.pt"
    if not ckpt_path.is_file():
        raise ConfigError(f"JEPA checkpoint not found for audit: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device_obj, weights_only=False)
    if payload.get("model_kind") != "jepa":
        raise ConfigError("attempted JEPA audit on non-JEPA checkpoint")
    model = JEPA(jepa_config_from_loaded(config)).to(device_obj)
    model.load_state_dict(payload["model_state"])
    model.eval()
    audit_dataset = load_jepa_dataset(
        config,
        fold_id=fold_id,
        synthetic=True,
        roles=("validation", "calibration", "evaluation"),
    )
    indices = _stratified_indices(audit_dataset, max_samples=max_audit_samples)
    batches: list[list[int]] = []
    batch_size = 16
    for start in range(0, len(indices), batch_size):
        batches.append(indices[start : start + batch_size])
    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for batch_indices in batches:
            context, _future = audit_dataset.load_batch(batch_indices)
            context = _move_context(context, device_obj)
            encoded = model.encode_context(
                context.surface,
                context.surface_mask,
                context.context,
                context.context_mask,
                asset_id=context.asset_id,
                time_mask=context.time_mask,
            )
            embeddings.append(encoded["h_t"].detach().cpu().numpy())
    embedding_matrix = (
        np.concatenate(embeddings, axis=0)
        if embeddings
        else np.zeros((0, model.config.encoder.d_model), dtype=np.float64)
    )
    collapse = collapse_detector(embedding_matrix)
    target_diffs = [
        float(
            torch.max(
                torch.abs(
                    target_param.detach().float()
                    - online_param.detach().float()
                )
            ).item()
        )
        for target_param, online_param in zip(
            model.target.parameters(), model.online.parameters(), strict=True
        )
    ]
    controls = run_synthetic_probe_control(seed=int(payload.get("seed", 42)))
    head_path = out_dir / "head.pt"
    head_status: dict[str, Any] = {"available": head_path.is_file()}
    if head_path.is_file():
        head_payload = torch.load(head_path, map_location=device_obj, weights_only=False)
        head_status.update(
            {
                "steps": int(head_payload.get("steps", 0)),
                "loss_last": head_payload.get("loss_last"),
            }
        )
    status = "ok" if not bool(collapse["collapsed"]) and controls["status"] == "ok" else "warning"
    report = {
        "schema_version": "1.0",
        "status": status,
        "model_type": "jepa",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "scientific_pass": False,
        "config_sha256": config.sha256,
        "seed": int(payload.get("seed", 42)),
        "device": str(device_obj),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_step": int(payload.get("step", 0)),
        "params": model.parameter_report(),
        "target_frozen": all(not p.requires_grad for p in model.target.parameters()),
        "target_max_abs_diff_from_online": max(target_diffs) if target_diffs else None,
        "target_ema_differs_from_online": bool(
            target_diffs and max(target_diffs) > 0.0
        ),
        "audit": {
            "roles": ["validation", "calibration", "evaluation"],
            "sample_count": int(embedding_matrix.shape[0]),
            "session_count": len(
                {
                    audit_dataset.records[index].session_date for index in indices
                }
            ),
            "batch_count": len(batches),
            "dataset_metadata": audit_dataset.metadata,
        },
        "collapse": collapse,
        "head": head_status,
        "synthetic_controls": controls,
        "notes": [
            "audit uses non-train D1 roles; sealed F is never loaded",
            "collapse thresholds are engineering stop heuristics, not alpha evidence",
            "synthetic controls validate mechanics only and do not qualify G2",
        ],
    }
    report_path = out_dir / "audit.json"
    atomic_write_json(report_path, report, canonical=True)
    return {
        **report,
        "report_path": str(report_path),
        "report_sha256": canonical_json_sha256(report),
    }
