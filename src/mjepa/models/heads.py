"""Numeric quantile forecast head with monotone parameterization (doc 06)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)


def monotone_quantile_triplet(
    a: Tensor, b: Tensor, c: Tensor
) -> dict[str, Tensor]:
    """q50=a, q10=a-softplus(b), q90=a+softplus(c)."""

    q50 = a
    q10 = a - F.softplus(b)
    q90 = a + F.softplus(c)
    return {"q10": q10, "q50": q50, "q90": q90}


class QuantileHead(nn.Module):
    """Input [context embedding, predicted latent] (256) -> quantiles."""

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 128,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim != 256:
            raise ValueError("numeric head input_dim must be 256")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, features: Tensor) -> dict[str, Tensor]:
        if features.shape[-1] != self.input_dim:
            raise ValueError("head features must have last dimension 256")
        raw = self.net(features)
        a = raw[..., 0]
        b = raw[..., 1]
        c = raw[..., 2]
        output = monotone_quantile_triplet(a, b, c)
        output["raw"] = raw
        return output

    def predict(
        self, h_t: Tensor, p_h: Tensor
    ) -> dict[str, Tensor]:
        if h_t.shape != p_h.shape:
            raise ValueError("h_t and p_h shapes must match")
        return self.forward(torch.cat([h_t, p_h], dim=-1))


def pinball_elementwise(
    target: Tensor, prediction: Tensor, quantile: float
) -> Tensor:
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be in (0,1)")
    error = target - prediction
    return torch.maximum(quantile * error, (quantile - 1.0) * error)


def pinball_loss_from_dict(
    predictions: Mapping[str, Tensor],
    target: Tensor,
    *,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    mask: Tensor | None = None,
) -> Tensor:
    """Mean pinball loss across quantiles and valid entries."""

    keys = {0.1: "q10", 0.5: "q50", 0.9: "q90"}
    valid_mask = (
        torch.ones_like(target, dtype=torch.bool)
        if mask is None
        else mask.to(dtype=torch.bool)
    )
    if target.shape != valid_mask.shape:
        raise ValueError("target and mask shapes must match")
    per_quantile: list[Tensor] = []
    for quantile in quantiles:
        key = keys.get(float(quantile))
        if key is None or key not in predictions:
            raise ValueError(f"missing prediction for quantile {quantile}")
        prediction = predictions[key]
        if prediction.shape != target.shape:
            raise ValueError("prediction and target shapes must match")
        per_quantile.append(
            pinball_elementwise(target, prediction, float(quantile))
        )
    stacked = torch.stack(per_quantile, dim=0)
    if not bool(valid_mask.any()):
        raise ValueError("masked pinball loss has zero valid entries")
    losses = stacked.mean(dim=0)
    return losses[valid_mask].mean()


def quantile_head_loss(
    predictions: Mapping[str, Tensor],
    target: Tensor,
    *,
    mask: Tensor | None = None,
) -> Tensor:
    return pinball_loss_from_dict(predictions, target, mask=mask)


__all__ = [
    "DEFAULT_QUANTILES",
    "QuantileHead",
    "monotone_quantile_triplet",
    "pinball_elementwise",
    "pinball_loss_from_dict",
    "quantile_head_loss",
]
