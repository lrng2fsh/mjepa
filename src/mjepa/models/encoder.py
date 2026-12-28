"""Snapshot, temporal and target encoders for MJEPA V1 (docs 04-05)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..exceptions import ConfigError
from .ema import copy_parameters_exact, freeze_module

PATCH_COUNT = 32
PATCH_WIDTH = 256
CONTEXT_DIM = 12
CELL_COUNT_CHANNEL = 13


@dataclass(frozen=True)
class EncoderConfig:
    d_model: int = 128
    asset_dim: int = 16
    heads: int = 4
    temporal_layers: int = 2
    ffn_dim: int = 256
    dropout: float = 0.1
    max_lags: int = 24
    max_assets: int = 64
    use_asset_id: bool = False
    surface_channels: int = 16
    rights: int = 2
    moneyness_bins: int = 16
    expiry_bins: int = 8
    patch_m: int = 4
    patch_e: int = 2

    def validate(self) -> None:
        if self.d_model != 128:
            raise ConfigError("V1 MJEPA requires d_model=128")
        if self.heads != 4:
            raise ConfigError("V1 MJEPA requires 4 attention heads")
        if self.temporal_layers != 2:
            raise ConfigError("V1 MJEPA requires 2 temporal layers")
        if self.ffn_dim != 256:
            raise ConfigError("V1 MJEPA requires ffn_dim=256")
        if self.d_model % self.heads != 0:
            raise ConfigError("d_model must be divisible by heads")
        if self.max_lags < 1:
            raise ConfigError("max_lags must be positive")
        if self.max_assets < 1 or self.asset_dim < 1:
            raise ConfigError("asset embedding dimensions must be positive")
        if not (0.0 <= self.dropout < 1.0):
            raise ConfigError("dropout must be in [0,1)")


def extract_patches_torch(
    surface: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor]:
    """Torch equivalent of tokenizers.patches.extract_patches (32 x 128)."""

    values = surface
    mask_tensor = mask.to(dtype=torch.bool)
    if values.shape != mask_tensor.shape:
        raise ValueError("surface and mask shapes differ")
    if tuple(values.shape[-4:]) != (2, 16, 8, 16):
        raise ValueError("surface/mask must have trailing shape (2,16,8,16)")
    leading = tuple(values.shape[:-4])
    # Right, moneyness group (4), moneyness local (4), expiry group (4),
    # expiry local (2), channel (16). Desired patch order is right, m_group,
    # e_group; flatten each patch as (m_local, e_local, channel).
    shaped = values.reshape(*leading, 2, 4, 4, 4, 2, 16)
    mask_shaped = mask_tensor.reshape(*leading, 2, 4, 4, 4, 2, 16)
    base = len(leading)
    permutation = (
        *range(base),
        base + 0,
        base + 1,
        base + 3,
        base + 2,
        base + 4,
        base + 5,
    )
    clean = shaped.permute(*permutation).reshape(*leading, PATCH_COUNT, 128)
    clean_mask = mask_shaped.permute(*permutation).reshape(
        *leading, PATCH_COUNT, 128
    )
    return clean, clean_mask


def patch_valid_torch(patch_mask: Tensor) -> Tensor:
    """A patch is valid if any economics channel (not cell count) is valid."""

    if patch_mask.shape[-1] != 128:
        raise ValueError("patch mask width must be 128")
    channel_ids = torch.arange(128, device=patch_mask.device) % 16
    economics = channel_ids != CELL_COUNT_CHANNEL
    return torch.any(patch_mask.to(dtype=torch.bool) & economics, dim=-1)


class SnapshotEncoder(nn.Module):
    """Per-snapshot 256->128->128 patch encoder + context/fusion."""

    def __init__(self, config: EncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or EncoderConfig()
        self.config.validate()
        d = self.config.d_model
        self.patch_fc1 = nn.Linear(PATCH_WIDTH, d)
        self.patch_fc2 = nn.Linear(d, d)
        self.right_embedding = nn.Embedding(2, d)
        self.m_embedding = nn.Embedding(4, d)
        self.e_embedding = nn.Embedding(4, d)
        self.missing_surface = nn.Parameter(torch.zeros(d))
        self.context_fc = nn.Linear(CONTEXT_DIM * 2, d)
        self.asset_embedding = nn.Embedding(
            self.config.max_assets, self.config.asset_dim
        )
        fusion_in = d + d + self.config.asset_dim + 1
        self.fusion = nn.Linear(fusion_in, d)
        self.norm = nn.LayerNorm(d)
        self.register_buffer(
            "patch_index_buffer",
            torch.arange(PATCH_COUNT, dtype=torch.long),
            persistent=False,
        )

    def _asset_vectors(
        self, leading: tuple[int, ...], asset_id: Tensor | None
    ) -> Tensor:
        shape = (*leading, self.config.asset_dim)
        if asset_id is None:
            return torch.zeros(shape, dtype=torch.float32, device=self.missing_surface.device)
        ids = asset_id.to(dtype=torch.long, device=self.missing_surface.device)
        if tuple(ids.shape) != leading:
            if (
                len(leading) >= 2
                and ids.ndim == 1
                and ids.shape[0] == leading[0]
            ):
                expand_shape = [leading[0]] + [1] * (len(leading) - 1)
                ids = ids.reshape(*expand_shape).expand(*leading)
            else:
                raise ValueError("asset_id shape must match surface leading shape")
        valid = (ids >= 0) & (ids < self.config.max_assets)
        safe_ids = torch.where(valid, ids, torch.zeros_like(ids))
        if not self.config.use_asset_id:
            return torch.zeros(shape, dtype=torch.float32, device=ids.device)
        embedded = self.asset_embedding(safe_ids)
        zeros = torch.zeros_like(embedded)
        return torch.where(valid.unsqueeze(-1), embedded, zeros)

    def forward(
        self,
        surface: Tensor,
        surface_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        asset_id: Tensor | None = None,
    ) -> Tensor:
        """Encode a (possibly batched) snapshot or sequence of snapshots."""

        if surface.ndim < 4 or tuple(surface.shape[-4:]) != (2, 16, 8, 16):
            raise ValueError("surface must have trailing shape (2,16,8,16)")
        leading = tuple(surface.shape[:-4])
        if context.shape != (*leading, CONTEXT_DIM):
            raise ValueError("context must have shape leading+(12,)")
        if context_mask.shape != context.shape:
            raise ValueError("context_mask must equal context shape")
        if surface_mask.shape != surface.shape:
            raise ValueError("surface_mask must equal surface shape")
        values, mask = extract_patches_torch(surface, surface_mask)
        patch_mask_bool = mask.to(dtype=torch.bool)
        packed = torch.cat(
            [torch.where(patch_mask_bool, values, 0.0), patch_mask_bool.float()],
            dim=-1,
        )
        hidden = F.gelu(self.patch_fc1(packed))
        hidden = self.patch_fc2(hidden)
        patch_ids = cast(Tensor, self.patch_index_buffer).to(hidden.device)
        right = patch_ids // 16
        moneyness_group = (patch_ids // 4) % 4
        expiry_group = patch_ids % 4
        hidden = (
            hidden
            + self.right_embedding(right).view(*([1] * len(leading)), PATCH_COUNT, -1)
            + self.m_embedding(moneyness_group).view(
                *([1] * len(leading)), PATCH_COUNT, -1
            )
            + self.e_embedding(expiry_group).view(
                *([1] * len(leading)), PATCH_COUNT, -1
            )
        )
        valid_patch = patch_valid_torch(patch_mask_bool)
        valid_float = valid_patch.unsqueeze(-1).float()
        hidden = hidden * valid_float
        counts = valid_float.sum(dim=-2)
        summed = hidden.sum(dim=-2)
        pooled = summed / torch.clamp(counts, min=1.0)
        has_valid = counts > 0.0
        missing = self.missing_surface.view(*([1] * len(leading)), -1).expand(
            *leading, self.config.d_model
        )
        surface_token = torch.where(has_valid, pooled, missing)
        availability = has_valid.float()

        context_valid = context_mask.to(dtype=torch.bool)
        context_input = torch.cat(
            [
                torch.where(context_valid, context, 0.0),
                context_valid.float(),
            ],
            dim=-1,
        )
        context_token = F.gelu(self.context_fc(context_input))
        asset_token = self._asset_vectors(leading, asset_id)
        fused = torch.cat(
            [surface_token, context_token, asset_token, availability], dim=-1
        )
        return cast(Tensor, self.norm(self.fusion(fused)))


class TemporalEncoder(nn.Module):
    """Past-only 2-layer temporal transformer with lag positions."""

    def __init__(self, config: EncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or EncoderConfig()
        self.config.validate()
        d = self.config.d_model
        self.lag_embedding = nn.Embedding(self.config.max_lags, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.config.heads,
            dim_feedforward=self.config.ffn_dim,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=self.config.temporal_layers, enable_nested_tensor=False
        )

    def forward(
        self, tokens: Tensor, time_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        if tokens.ndim != 3 or tokens.shape[-1] != self.config.d_model:
            raise ValueError("tokens must have shape [B,L,d_model]")
        if time_mask.shape != tokens.shape[:2]:
            raise ValueError("time_mask must have shape [B,L]")
        batch, length, _ = tokens.shape
        if length < 1 or length > self.config.max_lags:
            raise ValueError("sequence length must be in [1,max_lags]")
        valid = time_mask.to(dtype=torch.bool)
        if not bool(valid.any()):
            raise ValueError("all-missing history rejected")
        if not bool(valid[:, -1].all()):
            raise ValueError("decision context at latest time must be valid")
        positions = torch.arange(length, device=tokens.device)
        x = tokens + self.lag_embedding(positions).unsqueeze(0)
        output = self.encoder(x, src_key_padding_mask=~valid)
        latest = output[:, -1, :]
        return output, latest


class TargetSnapshotEncoder(nn.Module):
    """Frozen EMA copy of the online snapshot encoder (no temporal module)."""

    def __init__(
        self,
        online: SnapshotEncoder,
        config: EncoderConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or online.config
        self.snapshot = SnapshotEncoder(self.config)
        copy_parameters_exact(self.snapshot, online)
        freeze_module(self.snapshot)

    def forward(
        self,
        surface: Tensor,
        surface_mask: Tensor,
        context: Tensor,
        context_mask: Tensor,
        asset_id: Tensor | None = None,
    ) -> Tensor:
        with torch.no_grad():
            return cast(
                Tensor,
                self.snapshot(
                    surface, surface_mask, context, context_mask, asset_id
                ),
            )


__all__ = [
    "CELL_COUNT_CHANNEL",
    "CONTEXT_DIM",
    "EncoderConfig",
    "PATCH_COUNT",
    "PATCH_WIDTH",
    "SnapshotEncoder",
    "TargetSnapshotEncoder",
    "TemporalEncoder",
    "extract_patches_torch",
    "patch_valid_torch",
]
