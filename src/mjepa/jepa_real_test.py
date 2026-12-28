"""Pre-registered restricted JEPA vs matched supervised B3 test on real sequences.

This module trains a small temporal JEPA (masked-latent prediction with EMA
target encoder) and a matched supervised B3 from scratch on the same real
option-derived sequences, then evaluates on a frozen fold (default E5, 2026 H2).
It never accesses sealed holdout F and does not claim G0/G1/G2 scientific pass.
"""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import config_raw
from .evaluation.bootstrap import paired_block_bootstrap
from .exceptions import ConfigError
from .provenance import atomic_write_json, canonical_json_sha256, sha256_file
from .real_research import (
    FEATURE_NAMES,
    _code_revision,
    _covered_session,
    _evaluate_fold,
    _evaluate_model,
    _expected_sessions,
    _fold_specs,
    _sessions_for_fold,
    build_real_pilot_rows,
)
from .types import OPERATOR_RIGHTS_SCOPE, LoadedConfig

SEQUENCE_LENGTH = 12
MASK_LENGTH = 3
HIDDEN_DIM = 64
QUANTILES = (0.1, 0.5, 0.9)
ASSET_ORDER = ("SPY", "QQQ", "NVDA")
HIDDEN_LAYER = 64


def _environment() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": str(torch.__version__),
    }


def _load_fold_rows(
    config: LoadedConfig,
    fold_id: str,
    raw_root: Path,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    raw = config_raw(config)
    specs = _fold_specs(config, [fold_id])
    fold = specs[fold_id]
    sessions: list[str] = []
    session_set: set[str] = set()
    missing: list[str] = []
    for role in ("train", "validation", "calibration", "evaluation"):
        for session in _expected_sessions(fold[role]):
            if session in session_set:
                continue
            session_set.add(session)
            if _covered_session(raw_root, session, ASSET_ORDER):
                sessions.append(session)
            else:
                missing.append(session)
    if missing:
        raise ConfigError(
            f"missing raw coverage for {len(missing)} required sessions: {missing[:5]}"
        )
    sessions.sort()
    data_cfg = raw["data"]
    assert isinstance(data_cfg, Mapping)
    exclude_session_expiration = bool(
        data_cfg.get("exclude_session_expiration", True)
    )

    def _load(task: tuple[str, str]) -> list[dict[str, Any]]:
        session, asset = task
        return build_real_pilot_rows(
            raw_root,
            asset,
            session,
            exclude_session_expiration=exclude_session_expiration,
        )

    tasks = [(session, asset) for session in sessions for asset in ASSET_ORDER]
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for chunk in executor.map(_load, tasks):
            all_rows.extend(chunk)
    return all_rows, sessions, dict(fold)


@dataclass
class SequenceSet:
    x: Tensor  # [N, L, F]
    y: Tensor  # [N]
    assets: list[str]
    decision_ts: list[datetime]
    sessions: list[str]

    def __len__(self) -> int:
        return int(self.y.shape[0])


def _assemble_sequences(
    rows: Sequence[dict[str, Any]],
    allowed_sessions: set[str],
    *,
    train_feature_medians: np.ndarray | None = None,
    train_feature_mean: np.ndarray | None = None,
    train_feature_scale: np.ndarray | None = None,
    fit_stats: bool = False,
) -> tuple[SequenceSet, dict[str, np.ndarray]]:
    feature_names = FEATURE_NAMES
    row_feature_matrix = np.asarray(
        [
            [float(row["features"].get(name, float("nan"))) for name in feature_names]
            for row in rows
        ],
        dtype=np.float64,
    )
    if fit_stats:
        medians = np.nanmedian(row_feature_matrix, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        filled = np.where(
            np.isfinite(row_feature_matrix), row_feature_matrix, medians[None, :]
        )
        mean = np.mean(filled, axis=0)
        scale = np.std(filled, axis=0)
        scale = np.where(scale > 1e-8, scale, 1.0)
        stats = {
            "medians": medians,
            "mean": mean,
            "scale": scale,
        }
    else:
        if (
            train_feature_medians is None
            or train_feature_mean is None
            or train_feature_scale is None
        ):
            raise ValueError("training normalization stats are required")
        stats = {
            "medians": train_feature_medians,
            "mean": train_feature_mean,
            "scale": train_feature_scale,
        }
    medians = stats["medians"]
    mean = stats["mean"]
    scale = stats["scale"]
    features_norm = np.clip(
        (np.where(np.isfinite(row_feature_matrix), row_feature_matrix, medians[None, :])
         - mean[None, :])
        / scale[None, :],
        -8.0,
        8.0,
    )
    asset_index = {asset: idx for idx, asset in enumerate(ASSET_ORDER)}
    sequences: list[np.ndarray] = []
    targets: list[float] = []
    assets: list[str] = []
    decisions: list[datetime] = []
    sessions_out: list[str] = []
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        if str(row["session_date"]) not in allowed_sessions:
            continue
        key = (str(row["asset_id"]), str(row["session_date"]))
        groups.setdefault(key, []).append(index)
    for (asset, _session), indices in sorted(groups.items()):
        ordered = sorted(indices, key=lambda i: rows[i]["decision_ts"])
        if len(ordered) < SEQUENCE_LENGTH:
            continue
        asset_hot = np.zeros(len(ASSET_ORDER), dtype=np.float64)
        if asset in asset_index:
            asset_hot[asset_index[asset]] = 1.0
        for pos in range(SEQUENCE_LENGTH - 1, len(ordered)):
            window = ordered[pos - SEQUENCE_LENGTH + 1 : pos + 1]
            seq = np.concatenate(
                [
                    features_norm[window],
                    np.repeat(asset_hot[None, :], SEQUENCE_LENGTH, axis=0),
                ],
                axis=1,
            )
            sequences.append(seq.astype(np.float32))
            row = rows[ordered[pos]]
            targets.append(float(row["Y_H"]))
            assets.append(asset)
            decisions.append(cast(datetime, row["decision_ts"]))
            sessions_out.append(str(row["session_date"]))
    if not sequences:
        raise ConfigError("no sequences constructed")
    return (
        SequenceSet(
            x=torch.from_numpy(np.stack(sequences, axis=0)),
            y=torch.tensor(targets, dtype=torch.float32),
            assets=assets,
            decision_ts=decisions,
            sessions=sessions_out,
        ),
        stats,
    )


class TemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.gru(x)
        return cast(Tensor, out)


class QuantileHead(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM, head_dim: int = HIDDEN_LAYER) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 3),
        )

    def forward(self, h: Tensor) -> Tensor:
        raw = cast(Tensor, self.net(h))
        center = raw[..., 0]
        lower_width = F.softplus(raw[..., 1])
        upper_width = F.softplus(raw[..., 2])
        return torch.stack(
            [center - lower_width, center, center + upper_width], dim=-1
        )


class MaskedJEPA(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.context_encoder = TemporalEncoder(input_dim)
        self.target_encoder = TemporalEncoder(input_dim)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        self.mask_token = nn.Parameter(torch.zeros(input_dim))
        self.predictor = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
        )

    def context_outputs(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.context_encoder(x))

    @torch.no_grad()
    def target_outputs(self, x: Tensor) -> Tensor:
        return cast(Tensor, self.target_encoder(x))

    @torch.no_grad()
    def ema_update(self, decay: float) -> None:
        for target_param, source_param in zip(
            self.target_encoder.parameters(),
            self.context_encoder.parameters(),
            strict=False,
        ):
            target_param.data.mul_(decay).add_(
                source_param.data, alpha=1.0 - decay
            )


class SupervisedB3(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.encoder = TemporalEncoder(input_dim)
        self.head = QuantileHead()

    def forward(self, x: Tensor) -> Tensor:
        out = self.encoder(x)
        return cast(Tensor, self.head(out[:, -1, :]))


def _pinball_loss(predictions: Tensor, target: Tensor) -> Tensor:
    quantile_tensor = torch.tensor(
        QUANTILES, dtype=predictions.dtype, device=predictions.device
    )
    error = target[:, None] - predictions
    loss = torch.maximum(
        quantile_tensor[None, :] * error,
        (quantile_tensor[None, :] - 1.0) * error,
    )
    return loss.mean()


def _regularizer(embeddings: Tensor) -> Tensor:
    if embeddings.shape[0] < 2:
        return embeddings.new_zeros(())
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
    variance_loss = torch.relu(1.0 - std).mean()
    cov = (centered.T @ centered) / max(1, embeddings.shape[0] - 1)
    off_diagonal = cov - torch.diag(torch.diag(cov))
    covariance_loss = off_diagonal.pow(2).sum() / max(1, embeddings.shape[1])
    return variance_loss + 0.01 * covariance_loss


def _batches(n: int, batch_size: int, generator: torch.Generator) -> list[Tensor]:
    permutation = torch.randperm(n, generator=generator)
    return [permutation[start : start + batch_size] for start in range(0, n, batch_size)]


def _predict(
    model: SupervisedB3,
    dataset: SequenceSet,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            x = dataset.x[start : start + batch_size]
            pred = model(x).cpu().numpy()
            outputs.append(pred)
    return np.concatenate(outputs, axis=0)


def _evaluate_loss(model: SupervisedB3, dataset: SequenceSet) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(dataset), 512):
            x = dataset.x[start : start + 512]
            y = dataset.y[start : start + 512]
            pred = model(x)
            total += float(_pinball_loss(pred, y).item()) * y.shape[0]
            count += int(y.shape[0])
    return total / max(1, count)


def _train_supervised(
    dataset_train: SequenceSet,
    dataset_val: SequenceSet,
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
    model: SupervisedB3 | None = None,
) -> tuple[SupervisedB3, list[dict[str, float]]]:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    network = model if model is not None else SupervisedB3(int(dataset_train.x.shape[-1]))
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=0.01)
    generator = torch.Generator().manual_seed(int(seed))
    history: list[dict[str, float]] = []
    best_state = {
        key: value.detach().clone() for key, value in network.state_dict().items()
    }
    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        network.train()
        total = 0.0
        count = 0
        for batch_indices in _batches(len(dataset_train), 256, generator):
            x = dataset_train.x[batch_indices]
            y = dataset_train.y[batch_indices]
            predictions = network(x)
            loss = _pinball_loss(predictions, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item()) * y.shape[0]
            count += int(y.shape[0])
        val_loss = _evaluate_loss(network, dataset_val)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total / max(1, count),
                "val_loss": val_loss,
            }
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                key: value.detach().clone()
                for key, value in network.state_dict().items()
            }
    network.load_state_dict(best_state)
    return network, history


def _pretrain_jepa(
    dataset_train: SequenceSet,
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
) -> tuple[MaskedJEPA, list[float]]:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    input_dim = int(dataset_train.x.shape[-1])
    model = MaskedJEPA(input_dim)
    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters())
        + list(model.predictor.parameters())
        + [model.mask_token],
        lr=learning_rate,
        weight_decay=0.01,
    )
    generator = torch.Generator().manual_seed(int(seed) + 17)
    history: list[float] = []
    for _epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        decay = 0.99
        for batch_indices in _batches(len(dataset_train), 256, generator):
            x = dataset_train.x[batch_indices]
            batch_size = x.shape[0]
            mask = torch.zeros(
                (batch_size, SEQUENCE_LENGTH), dtype=torch.bool
            )
            starts = torch.randint(
                0,
                SEQUENCE_LENGTH - MASK_LENGTH + 1,
                (batch_size,),
                generator=generator,
            )
            for row_index, start in enumerate(starts.tolist()):
                mask[row_index, start : start + MASK_LENGTH] = True
            masked_x = x.clone()
            masked_x[mask] = model.mask_token
            context_out = model.context_outputs(masked_x)
            with torch.no_grad():
                target_out = model.target_outputs(x)
            predictions = model.predictor(context_out[mask])
            targets = target_out[mask].detach()
            if predictions.shape[0] > 0:
                latent_loss = F.smooth_l1_loss(predictions, targets)
            else:
                latent_loss = predictions.new_zeros(())
            reg_loss = _regularizer(context_out.reshape(-1, HIDDEN_DIM))
            loss = latent_loss + 0.1 * reg_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.ema_update(decay)
            total += float(loss.item()) * batch_size
            count += int(batch_size)
        history.append(total / max(1, count))
    return model, history


def _conformal_adjust(
    cal_predictions: np.ndarray,
    cal_y: np.ndarray,
    cal_assets: Sequence[str],
    eval_predictions: np.ndarray,
    eval_assets: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    adjusted = eval_predictions.copy()
    params: dict[str, Any] = {}
    pooled_scores: list[np.ndarray] = []
    pooled_residuals: list[np.ndarray] = []
    per_asset: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for asset in ASSET_ORDER:
        mask = np.asarray([item == asset for item in cal_assets], dtype=bool)
        if not bool(mask.any()):
            continue
        pred = cal_predictions[mask]
        y = cal_y[mask]
        scores = np.maximum(pred[:, 0] - y, y - pred[:, 2])
        residuals = y - pred[:, 1]
        per_asset[asset] = (scores, residuals)
        pooled_scores.append(scores)
        pooled_residuals.append(residuals)
    pooled_score_array = (
        np.concatenate(pooled_scores) if pooled_scores else np.zeros(1)
    )
    pooled_residual_array = (
        np.concatenate(pooled_residuals) if pooled_residuals else np.zeros(1)
    )
    for asset in ASSET_ORDER:
        eval_mask = np.asarray([item == asset for item in eval_assets], dtype=bool)
        if not bool(eval_mask.any()):
            continue
        if asset in per_asset:
            scores, residuals = per_asset[asset]
        else:
            scores, residuals = pooled_score_array, pooled_residual_array
        level = min(1.0, 0.8 * (1.0 + 1.0 / max(1, scores.size)))
        adjustment = float(np.quantile(scores, level, method="higher"))
        median_shift = float(np.median(residuals))
        sub = adjusted[eval_mask]
        q10 = sub[:, 0] - adjustment
        q50 = sub[:, 1] + median_shift
        q90 = sub[:, 2] + adjustment
        ordered = np.sort(np.vstack([q10, q50, q90]), axis=0).T
        adjusted[eval_mask] = ordered
        params[asset] = {
            "conformal_adjustment": adjustment,
            "median_shift": median_shift,
            "calibration_n": int(scores.size),
        }
    return adjusted, params


def _collapse_metrics(
    model: SupervisedB3,
    dataset: SequenceSet,
) -> dict[str, Any]:
    model.eval()
    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(dataset), 512):
            x = dataset.x[start : start + 512]
            out = model.encoder(x)
            emb = out[:, -1, :].cpu().numpy()
            embeddings.append(emb)
    matrix = np.concatenate(embeddings, axis=0)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    covariance = (centered.T @ centered) / max(1, matrix.shape[0] - 1)
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.clip(eigenvalues, 1e-12, None)
    probabilities = eigenvalues / eigenvalues.sum()
    effective_rank = float(np.exp(-np.sum(probabilities * np.log(probabilities))))
    median_std = float(np.median(np.std(matrix, axis=0)))
    normalized = matrix / np.maximum(
        np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12
    )
    if matrix.shape[0] > 1:
        cosine_sum = float(np.sum(normalized @ normalized.T) - matrix.shape[0])
        pair_count = matrix.shape[0] * (matrix.shape[0] - 1)
        mean_cosine = cosine_sum / max(1, pair_count)
    else:
        mean_cosine = 1.0
    return {
        "effective_rank": effective_rank,
        "median_feature_std": median_std,
        "mean_pairwise_cosine": mean_cosine,
        "collapse_detected": bool(
            effective_rank < 8.0 or median_std < 0.05 or mean_cosine > 0.98
        ),
    }


def run_jepa_test(
    config: LoadedConfig,
    *,
    raw_root: str | Path = "data/real_research_raw",
    fold_id: str = "E5",
    seeds: Sequence[int] = (42, 43, 44),
    pretrain_epochs: int = 6,
    supervised_epochs: int = 12,
    finetune_epochs: int = 6,
    learning_rate: float = 3e-4,
) -> dict[str, Any]:
    root = Path(raw_root)
    if not root.is_absolute():
        root = (config.root / root).resolve()
    if not root.is_dir():
        raise ConfigError(f"raw research root missing: {root}")
    specs = _fold_specs(config, [fold_id])
    fold = specs[fold_id]
    raw = config_raw(config)
    data_cfg = raw["data"]
    evaluation_cfg = raw["evaluation"]
    assert isinstance(data_cfg, Mapping)
    assert isinstance(evaluation_cfg, Mapping)
    embargo = int(data_cfg.get("validation_embargo_sessions", 1))
    all_rows, sessions, fold_dict = _load_fold_rows(config, fold_id, root)
    role_sessions = _sessions_for_fold(fold_dict, sessions, embargo=embargo)
    role_sets = {role: set(role_sessions[role]) for role in role_sessions}
    train_rows = [row for row in all_rows if row["session_date"] in role_sets["train"]]
    # Fit training-only imputation/scaling on unique train rows.
    feature_matrix = np.asarray(
        [
            [float(row["features"].get(name, float("nan"))) for name in FEATURE_NAMES]
            for row in train_rows
        ],
        dtype=np.float64,
    )
    train_medians = np.nanmedian(feature_matrix, axis=0)
    train_medians = np.where(np.isfinite(train_medians), train_medians, 0.0)
    filled = np.where(np.isfinite(feature_matrix), feature_matrix, train_medians[None, :])
    train_mean = np.mean(filled, axis=0)
    train_scale = np.std(filled, axis=0)
    train_scale = np.where(train_scale > 1e-8, train_scale, 1.0)
    datasets: dict[str, SequenceSet] = {}
    for role in ("train", "validation", "calibration", "evaluation"):
        dataset, _ = _assemble_sequences(
            all_rows,
            role_sets[role],
            train_feature_medians=train_medians,
            train_feature_mean=train_mean,
            train_feature_scale=train_scale,
            fit_stats=False,
        )
        datasets[role] = dataset
    # Existing tabular baselines on the same fold rows/sessions.
    baseline_report = _evaluate_fold(
        config,
        fold_id,
        fold,
        all_rows,
        sessions,
        _code_revision(config.root),
    )
    baseline_eval = baseline_report["evaluation"]

    seed_results: list[dict[str, Any]] = []
    start_time = time.perf_counter()
    prediction_by_seed: dict[int, dict[str, np.ndarray]] = {}
    for seed in seeds:
        seed_start = time.perf_counter()
        jepa_model, pretrain_history = _pretrain_jepa(
            datasets["train"],
            seed=int(seed),
            epochs=pretrain_epochs,
            learning_rate=learning_rate,
        )
        b3 = SupervisedB3(int(datasets["train"].x.shape[-1]))
        b3, b3_history = _train_supervised(
            datasets["train"],
            datasets["validation"],
            seed=int(seed),
            epochs=supervised_epochs,
            learning_rate=learning_rate,
            model=b3,
        )
        jepa_supervised = SupervisedB3(int(datasets["train"].x.shape[-1]))
        jepa_supervised.encoder.load_state_dict(jepa_model.context_encoder.state_dict())
        jepa_supervised, jepa_ft_history = _train_supervised(
            datasets["train"],
            datasets["validation"],
            seed=int(seed),
            epochs=finetune_epochs,
            learning_rate=learning_rate / 3.0,
            model=jepa_supervised,
        )
        cal_b3 = _predict(b3, datasets["calibration"])
        cal_jepa = _predict(jepa_supervised, datasets["calibration"])
        eval_b3 = _predict(b3, datasets["evaluation"])
        eval_jepa = _predict(jepa_supervised, datasets["evaluation"])
        y_cal = datasets["calibration"].y.numpy().astype(np.float64)
        y_eval = datasets["evaluation"].y.numpy().astype(np.float64)
        cal_b3_adj, cal_params_b3 = _conformal_adjust(
            cal_b3,
            y_cal,
            datasets["calibration"].assets,
            eval_b3,
            datasets["evaluation"].assets,
        )
        cal_jepa_adj, cal_params_jepa = _conformal_adjust(
            cal_jepa,
            y_cal,
            datasets["calibration"].assets,
            eval_jepa,
            datasets["evaluation"].assets,
        )
        eval_rows = [
            {
                "asset_id": asset,
                "decision_ts": decision_ts,
                "Y_H": float(y_eval[index]),
            }
            for index, (asset, decision_ts) in enumerate(
                zip(
                    datasets["evaluation"].assets,
                    datasets["evaluation"].decision_ts,
                    strict=False,
                )
            )
        ]
        b3_metrics = _evaluate_model(
            "B3_supervised",
            eval_rows,
            {
                "q10": cal_b3_adj[:, 0],
                "q50": cal_b3_adj[:, 1],
                "q90": cal_b3_adj[:, 2],
            },
        )
        jepa_metrics = _evaluate_model(
            "JEPA_finetuned",
            eval_rows,
            {
                "q10": cal_jepa_adj[:, 0],
                "q50": cal_jepa_adj[:, 1],
                "q90": cal_jepa_adj[:, 2],
            },
        )
        b3_collapse = _collapse_metrics(b3, datasets["evaluation"])
        jepa_collapse = _collapse_metrics(jepa_supervised, datasets["evaluation"])
        comparison = paired_block_bootstrap(
            b3_metrics["daily_loss_series"],
            jepa_metrics["daily_loss_series"],
            block_length=int(evaluation_cfg["bootstrap_days"]),
            resamples=int(evaluation_cfg["bootstrap_resamples"]),
            seed=int(evaluation_cfg["bootstrap_seed"]),
            min_days=int(evaluation_cfg["min_eval_sessions"]),
        )
        prediction_by_seed[int(seed)] = {
            "jepa_q10": cal_jepa_adj[:, 0],
            "jepa_q50": cal_jepa_adj[:, 1],
            "jepa_q90": cal_jepa_adj[:, 2],
            "b3_q10": cal_b3_adj[:, 0],
            "b3_q50": cal_b3_adj[:, 1],
            "b3_q90": cal_b3_adj[:, 2],
        }
        seed_results.append(
            {
                "seed": int(seed),
                "pretrain_loss_history": pretrain_history,
                "b3_history": b3_history,
                "jepa_finetune_history": jepa_ft_history,
                "b3": b3_metrics,
                "jepa": jepa_metrics,
                "jepa_vs_b3": comparison,
                "b3_calibration": cal_params_b3,
                "jepa_calibration": cal_params_jepa,
                "b3_collapse": b3_collapse,
                "jepa_collapse": jepa_collapse,
                "parameter_counts": {
                    "b3_trainable": int(
                        sum(p.numel() for p in b3.parameters() if p.requires_grad)
                    ),
                    "jepa_supervised_trainable": int(
                        sum(
                            p.numel()
                            for p in jepa_supervised.parameters()
                            if p.requires_grad
                        )
                    ),
                    "jepa_pretrain_trainable": int(
                        sum(
                            p.numel()
                            for p in jepa_model.parameters()
                            if p.requires_grad
                        )
                    ),
                },
                "elapsed_seconds": round(time.perf_counter() - seed_start, 2),
            }
        )
    primary = next(item for item in seed_results if item["seed"] == int(seeds[0]))
    comparison_primary = primary["jepa_vs_b3"]
    jepa_primary = primary["jepa"]
    b3_primary = primary["b3"]
    eval_days = int(jepa_primary["day_count"])
    min_days = int(evaluation_cfg["min_eval_sessions"])
    min_rel = float(evaluation_cfg.get("primary_min_rel_improvement", 0.02))
    rel = comparison_primary.get("mean_relative_improvement")
    lower_positive = bool(comparison_primary.get("ci95_lower_positive", False))
    collapse_detected = bool(primary["jepa_collapse"]["collapse_detected"])
    calibration_status = str(jepa_primary.get("calibration_status", "unknown"))
    criteria = {
        "sufficient_sample": bool(eval_days >= min_days),
        "relative_improvement_at_least_2pct": bool(
            rel is not None and float(rel) >= min_rel
        ),
        "paired_ci95_lower_positive": lower_positive,
        "no_collapse": not collapse_detected,
        "calibrated_coverage_0_75_0_85": calibration_status == "calibrated",
    }
    all_criteria = all(criteria.values())
    status = (
        "SUPPORTED_PENDING_INDEPENDENT_REVIEW"
        if all_criteria
        else ("NOT_SUPPORTED" if eval_days >= min_days else "INCONCLUSIVE")
    )
    secondary: dict[str, Any] = {}
    for baseline_name in (
        "B1_persistence",
        "B2_gbr_full",
        "B2_ridge_full",
    ):
        baseline = baseline_eval.get(baseline_name)
        if baseline is None:
            continue
        comparison_jepa = paired_block_bootstrap(
            baseline["daily_loss_series"],
            jepa_primary["daily_loss_series"],
            block_length=int(evaluation_cfg["bootstrap_days"]),
            resamples=int(evaluation_cfg["bootstrap_resamples"]),
            seed=int(evaluation_cfg["bootstrap_seed"]),
            min_days=min_days,
        )
        comparison_b3 = paired_block_bootstrap(
            baseline["daily_loss_series"],
            b3_primary["daily_loss_series"],
            block_length=int(evaluation_cfg["bootstrap_days"]),
            resamples=int(evaluation_cfg["bootstrap_resamples"]),
            seed=int(evaluation_cfg["bootstrap_seed"]),
            min_days=min_days,
        )
        secondary[baseline_name] = {
            "baseline_loss": baseline["pinball_loss"],
            "jepa_loss": jepa_primary["pinball_loss"],
            "b3_loss": b3_primary["pinball_loss"],
            "jepa_vs_baseline": comparison_jepa,
            "b3_vs_baseline": comparison_b3,
        }
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": status,
        "criteria": criteria,
        "scientific_pass": False,
        "g0_claimed": False,
        "g1_claimed": False,
        "g2_claimed": False,
        "restricted_data_study": True,
        "synthetic": False,
        "fold": fold_id,
        "rights_scope_id": OPERATOR_RIGHTS_SCOPE,
        "config_sha256": config.sha256,
        "code_revision": _code_revision(config.root),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": _environment(),
        "raw_root": str(root),
        "raw_manifest_path": str(root / "manifest.json"),
        "raw_manifest_sha256": (
            sha256_file(root / "manifest.json")
            if (root / "manifest.json").is_file()
            else None
        ),
        "protocol_sha256": (
            sha256_file(config.root / "research" / "JEPA-SERIOUS-TEST-PROTOCOL.md")
            if (config.root / "research" / "JEPA-SERIOUS-TEST-PROTOCOL.md").is_file()
            else None
        ),
        "sessions": {
            role: len(role_sessions[role])
            for role in ("train", "validation", "calibration", "evaluation")
        },
        "sequence_counts": {
            role: len(datasets[role])
            for role in ("train", "validation", "calibration", "evaluation")
        },
        "sequence_length": SEQUENCE_LENGTH,
        "feature_names": list(FEATURE_NAMES),
        "model": {
            "encoder": "1-layer GRU hidden=64 input=21 (18 features + 3 asset one-hot)",
            "sequence_length": SEQUENCE_LENGTH,
            "jepa_mask_length": MASK_LENGTH,
            "jepa_pretrain_epochs": pretrain_epochs,
            "supervised_epochs": supervised_epochs,
            "jepa_finetune_epochs": finetune_epochs,
            "learning_rate": learning_rate,
            "seeds": [int(seed) for seed in seeds],
        },
        "primary_seed": int(seeds[0]),
        "primary_comparison": {
            "baseline": "B3_supervised",
            "model": "JEPA_finetuned",
            **comparison_primary,
        },
        "jepa_primary_metrics": jepa_primary,
        "b3_primary_metrics": b3_primary,
        "seed_results": seed_results,
        "secondary_vs_tabular_baselines": secondary,
        "baseline_tabular_report": {
            "status": baseline_report.get("status"),
            "fold": fold_id,
            "evaluation_day_count": baseline_report.get("evaluation_day_count"),
            "comparisons": baseline_report.get("comparisons"),
            "evaluation": {
                name: {
                    "pinball_loss": item.get("pinball_loss"),
                    "coverage_q10_q90": item.get("coverage_q10_q90"),
                    "calibration_status": item.get("calibration_status"),
                }
                for name, item in baseline_eval.items()
            },
        },
        "collapse": primary["jepa_collapse"],
        "limitations": [
            "restricted option-Greek underlying_price observations, not verified OHLCV bars",
            "no provider publication/availability timestamps; event timestamps treated "
            "as available",
            "near-ATM 4-strike chain, first-order Greeks only; second-order Greeks "
            "require upgrade",
            "small GRU sequence model; not the canonical V1 surface-patch JEPA architecture",
            "no B3/JEPA tuning on E6; validation split selected checkpoints",
            "G0/G1/G2 not claimed; scientific_pass false pending independent review",
        ],
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }
    report["report_hash"] = canonical_json_sha256(report)
    out_dir = config.artifact_dir / "jepa_serious_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{fold_id}_report.json"
    atomic_write_json(report_path, report, canonical=True)
    return {**report, "report_path": str(report_path)}


__all__ = ["MaskedJEPA", "SupervisedB3", "run_jepa_test"]
