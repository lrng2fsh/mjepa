"""MJEPA V1 model, target branch and latent losses (doc 05)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import config_raw
from ..types import LoadedConfig
from .ema import freeze_module
from .encoder import EncoderConfig, SnapshotEncoder, TargetSnapshotEncoder, TemporalEncoder
from .heads import QuantileHead


@dataclass(frozen=True)
class JEPAConfig:
    encoder: EncoderConfig = EncoderConfig()
    horizon_steps: tuple[int, ...] = (1, 3, 6, 12)
    loss_beta: float = 1.0
    variance_weight: float = 1.0
    covariance_weight: float = 0.01


def jepa_config_from_loaded(config: LoadedConfig) -> JEPAConfig:
    raw = config_raw(config)
    model_cfg = raw["model"]
    data_cfg = raw["data"]
    train_cfg = raw["train"]
    assert isinstance(model_cfg, Mapping)
    assert isinstance(data_cfg, Mapping)
    assert isinstance(train_cfg, Mapping)
    encoder = EncoderConfig(
        d_model=int(model_cfg["d_model"]),
        asset_dim=int(model_cfg["asset_dim"]),
        heads=int(model_cfg["heads"]),
        temporal_layers=int(model_cfg["temporal_layers"]),
        ffn_dim=int(model_cfg["ffn_dim"]),
        dropout=float(model_cfg["dropout"]),
        max_lags=int(data_cfg["lookback_steps"]),
        max_assets=64,
        use_asset_id=bool(model_cfg["use_asset_id"]),
    )
    return JEPAConfig(
        encoder=encoder,
        horizon_steps=tuple(int(value) for value in data_cfg["horizon_steps"]),
        loss_beta=float(model_cfg.get("loss_beta", 1.0)),
        variance_weight=float(model_cfg.get("variance_weight", 1.0)),
        covariance_weight=float(model_cfg.get("covariance_weight", 0.01)),
    )


def masked_smooth_l1(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor | None = None,
    *,
    beta: float = 1.0,
) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    valid_mask = (
        torch.ones(prediction.shape[:-1], dtype=torch.bool, device=prediction.device)
        if mask is None
        else mask.to(dtype=torch.bool)
    )
    if tuple(valid_mask.shape) != tuple(prediction.shape[:-1]):
        raise ValueError("mask shape must match prediction leading shape")
    if not bool(valid_mask.any()):
        raise ValueError("masked latent loss has zero valid entries")
    per_entry = F.smooth_l1_loss(
        prediction, target.detach(), reduction="none", beta=float(beta)
    ).mean(dim=-1)
    return per_entry[valid_mask].mean()


def variance_covariance_regularizers(
    embeddings: Tensor,
    *,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Unbiased variance floor and off-diagonal covariance penalty."""

    if embeddings.ndim != 2:
        raise ValueError("embeddings must be [N,D]")
    if not bool(torch.isfinite(embeddings).all()):
        raise ValueError("non-finite online embeddings")
    n, d = embeddings.shape
    zero = torch.zeros((), dtype=embeddings.dtype, device=embeddings.device)
    if n < 2:
        return {
            "variance_loss": zero,
            "covariance_loss": zero,
            "skipped": True,
            "reason": "insufficient_valid_examples",
            "n": int(n),
        }
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    std = torch.sqrt(torch.var(embeddings, dim=0, unbiased=True) + float(eps))
    variance_loss = torch.relu(1.0 - std).mean()
    covariance = (centered.T @ centered) / float(n - 1)
    squared = covariance * covariance
    diagonal = torch.diagonal(covariance)
    off_diagonal = squared.sum() - (diagonal * diagonal).sum()
    covariance_loss = off_diagonal / float(d)
    return {
        "variance_loss": variance_loss,
        "covariance_loss": covariance_loss,
        "skipped": False,
        "reason": None,
        "n": int(n),
    }


class JEPA(nn.Module):
    """Online context encoder/predictor plus frozen EMA target encoder."""

    def __init__(self, config: JEPAConfig | None = None) -> None:
        super().__init__()
        self.config = config or JEPAConfig()
        self.config.encoder.validate()
        if not self.config.horizon_steps:
            raise ValueError("horizon_steps must be non-empty")
        self.online = SnapshotEncoder(self.config.encoder)
        self.temporal = TemporalEncoder(self.config.encoder)
        self.target = TargetSnapshotEncoder(self.online, self.config.encoder)
        self.horizon_embedding = nn.Embedding(
            len(self.config.horizon_steps), self.config.encoder.d_model
        )
        self.predictor = nn.Sequential(
            nn.Linear(self.config.encoder.d_model, self.config.encoder.ffn_dim),
            nn.GELU(),
            nn.Linear(self.config.encoder.ffn_dim, self.config.encoder.d_model),
        )
        self._freeze_target()

    def _freeze_target(self) -> None:
        freeze_module(self.target)
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> JEPA:
        super().train(mode)
        self.target.eval()
        return self

    def online_parameters(self) -> list[nn.Parameter]:
        seen: set[int] = set()
        parameters: list[nn.Parameter] = []
        for module in (self.online, self.temporal, self.horizon_embedding, self.predictor):
            for parameter in module.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    parameters.append(parameter)
        return parameters

    def parameter_report(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        online = sum(
            p.numel()
            for module in (self.online, self.temporal, self.horizon_embedding, self.predictor)
            for p in module.parameters()
        )
        target = sum(p.numel() for p in self.target.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": int(total),
            "online": int(online),
            "target": int(target),
            "trainable": int(trainable),
        }

    def encode_context(
        self,
        surface: Tensor,
        surface_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        asset_id: Tensor | None = None,
        time_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if surface.ndim != 6:
            raise ValueError("context surface must be [B,L,2,16,8,16]")
        batch, length = int(surface.shape[0]), int(surface.shape[1])
        if time_mask is None:
            time_mask = torch.ones((batch, length), dtype=torch.bool, device=surface.device)
        snapshot_tokens = self.online(
            surface, surface_mask, context, context_mask, asset_id
        )
        tokens, h_t = self.temporal(snapshot_tokens, time_mask)
        return {
            "tokens": tokens,
            "h_t": h_t,
            "snapshot_tokens": snapshot_tokens,
        }

    def predict_latent(self, h_t: Tensor) -> Tensor:
        if h_t.ndim != 2 or h_t.shape[-1] != self.config.encoder.d_model:
            raise ValueError("h_t must be [B,d_model]")
        horizons = torch.arange(
            len(self.config.horizon_steps), device=h_t.device, dtype=torch.long
        )
        horizon_tokens = self.horizon_embedding(horizons).unsqueeze(0).expand(
            h_t.shape[0], -1, -1
        )
        combined = h_t.unsqueeze(1) + horizon_tokens
        return cast(Tensor, self.predictor(combined))

    def forward_context(
        self,
        surface: Tensor,
        surface_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        asset_id: Tensor | None = None,
        time_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        encoded = self.encode_context(
            surface,
            surface_mask,
            context,
            context_mask,
            asset_id=asset_id,
            time_mask=time_mask,
        )
        encoded["prediction"] = self.predict_latent(encoded["h_t"])
        return encoded

    def encode_target(
        self,
        future_surface: Tensor,
        future_surface_mask: Tensor,
        future_context: Tensor,
        future_context_mask: Tensor,
        asset_id: Tensor | None = None,
        horizon_valid: Tensor | None = None,
    ) -> Tensor:
        if future_surface.ndim != 6:
            raise ValueError("future surface must be [B,H,2,16,8,16]")
        batch, horizons = int(future_surface.shape[0]), int(future_surface.shape[1])
        if horizon_valid is None:
            horizon_valid = torch.ones(
                (batch, horizons), dtype=torch.bool, device=future_surface.device
            )
        if not bool(horizon_valid.to(dtype=torch.bool).any()):
            raise ValueError("target batch has zero valid horizons")
        with torch.no_grad():
            return cast(
                Tensor,
                self.target(
                    future_surface,
                    future_surface_mask,
                    future_context,
                    future_context_mask,
                    asset_id,
                ),
            )

    def jepa_loss(
        self,
        prediction: Tensor,
        target_latent: Tensor,
        horizon_valid: Tensor,
        online_embeddings: Tensor,
    ) -> dict[str, Any]:
        if prediction.shape != target_latent.shape:
            raise ValueError("prediction and target latent shapes must match")
        pred_loss = masked_smooth_l1(
            prediction,
            target_latent,
            mask=horizon_valid,
            beta=self.config.loss_beta,
        )
        reg = variance_covariance_regularizers(online_embeddings)
        var_loss = reg["variance_loss"]
        cov_loss = reg["covariance_loss"]
        total = (
            pred_loss
            + float(self.config.variance_weight) * var_loss
            + float(self.config.covariance_weight) * cov_loss
        )
        if not bool(torch.isfinite(total)):
            raise ValueError("non-finite JEPA loss")
        return {
            "total": total,
            "prediction": pred_loss,
            "variance": var_loss,
            "covariance": cov_loss,
            "regularizer_skipped": bool(reg["skipped"]),
            "regularizer_skip_reason": reg["reason"],
            "valid_horizons": int(horizon_valid.to(dtype=torch.bool).sum().item()),
            "valid_samples": int(online_embeddings.shape[0]),
        }


class SupervisedB3(nn.Module):
    """Same-capacity supervised numerical temporal network (B3 baseline)."""

    def __init__(self, config: JEPAConfig | None = None) -> None:
        super().__init__()
        self.config = config or JEPAConfig()
        self.config.encoder.validate()
        self.online = SnapshotEncoder(self.config.encoder)
        self.temporal = TemporalEncoder(self.config.encoder)
        self.horizon_embedding = nn.Embedding(
            len(self.config.horizon_steps), self.config.encoder.d_model
        )
        self.predictor = nn.Sequential(
            nn.Linear(self.config.encoder.d_model, self.config.encoder.ffn_dim),
            nn.GELU(),
            nn.Linear(self.config.encoder.ffn_dim, self.config.encoder.d_model),
        )
        self.head = QuantileHead(256, self.config.encoder.d_model)

    def parameter_report(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        return {"total": int(total), "trainable": int(total), "online": int(total)}

    def forward_context(
        self,
        surface: Tensor,
        surface_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        asset_id: Tensor | None = None,
        time_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        if surface.ndim != 6:
            raise ValueError("context surface must be [B,L,2,16,8,16]")
        batch, length = int(surface.shape[0]), int(surface.shape[1])
        if time_mask is None:
            time_mask = torch.ones(
                (batch, length), dtype=torch.bool, device=surface.device
            )
        snapshot_tokens = self.online(
            surface, surface_mask, context, context_mask, asset_id
        )
        tokens, h_t = self.temporal(snapshot_tokens, time_mask)
        horizons = torch.arange(
            len(self.config.horizon_steps), device=h_t.device, dtype=torch.long
        )
        horizon_tokens = self.horizon_embedding(horizons).unsqueeze(0).expand(
            batch, -1, -1
        )
        prediction = self.predictor(h_t.unsqueeze(1) + horizon_tokens)
        expanded_h = h_t.unsqueeze(1).expand(-1, len(self.config.horizon_steps), -1)
        features = torch.cat([expanded_h, prediction], dim=-1)
        return {
            "tokens": tokens,
            "h_t": h_t,
            "prediction": prediction,
            "quantiles": self.head(features),
        }


__all__ = [
    "JEPA",
    "JEPAConfig",
    "SupervisedB3",
    "jepa_config_from_loaded",
    "masked_smooth_l1",
    "variance_covariance_regularizers",
]
