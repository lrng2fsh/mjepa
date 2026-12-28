"""Target-copy initialization and EMA update utilities (doc 05)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def freeze_module(module: Any) -> Any:
    """Freeze all parameters and switch the module to eval mode."""

    for parameter in module.parameters():
        parameter.requires_grad_(False)
    module.eval()
    return module


def copy_parameters_exact(target: Any, source: Any) -> float:
    """Copy parameters and buffers elementwise; return maximum absolute change."""

    source_params = dict(source.named_parameters())
    target_params = dict(target.named_parameters())
    if set(source_params) != set(target_params):
        raise ValueError("source and target parameter names differ")
    max_diff = 0.0
    with torch.no_grad():
        for name, target_parameter in target_params.items():
            source_parameter = source_params[name]
            if source_parameter.shape != target_parameter.shape:
                raise ValueError(f"parameter shape mismatch for {name}")
            difference = float(
                torch.max(
                    torch.abs(
                        target_parameter.detach().float()
                        - source_parameter.detach().float()
                    )
                ).item()
            )
            max_diff = max(max_diff, difference)
            target_parameter.copy_(source_parameter.detach())
        source_buffers = dict(source.named_buffers())
        target_buffers = dict(target.named_buffers())
        if set(source_buffers) != set(target_buffers):
            raise ValueError("source and target buffer names differ")
        for name, target_buffer in target_buffers.items():
            source_buffer = source_buffers[name]
            if source_buffer.shape != target_buffer.shape:
                raise ValueError(f"buffer shape mismatch for {name}")
            target_buffer.copy_(source_buffer.detach())
    return max_diff


def ema_update(target: Any, source: Any, decay: float) -> float:
    """Apply bar <- decay * bar + (1-decay) * theta elementwise on float32.

    Buffers (if any) are copied exactly from the online source. Returns the
    largest elementwise absolute change in the target parameters.
    """

    if not np.isfinite(decay) or decay < 0.0 or decay > 1.0:
        raise ValueError("decay must be finite and in [0, 1]")
    source_params = dict(source.named_parameters())
    target_params = dict(target.named_parameters())
    if set(source_params) != set(target_params):
        raise ValueError("source and target parameter names differ")
    max_diff = 0.0
    with torch.no_grad():
        for name, target_parameter in target_params.items():
            source_parameter = source_params[name]
            if source_parameter.shape != target_parameter.shape:
                raise ValueError(f"parameter shape mismatch for {name}")
            if not bool(torch.isfinite(source_parameter).all()):
                raise ValueError(f"non-finite source parameter: {name}")
            old = target_parameter.detach().float().clone()
            updated = float(decay) * old + (1.0 - float(decay)) * (
                source_parameter.detach().float()
            )
            max_diff = max(
                max_diff, float(torch.max(torch.abs(updated - old)).item())
            )
            target_parameter.copy_(updated.to(dtype=target_parameter.dtype))
        source_buffers = dict(source.named_buffers())
        target_buffers = dict(target.named_buffers())
        if set(source_buffers) != set(target_buffers):
            raise ValueError("source and target buffer names differ")
        for name, target_buffer in target_buffers.items():
            source_buffer = source_buffers[name]
            if source_buffer.shape != target_buffer.shape:
                raise ValueError(f"buffer shape mismatch for {name}")
            target_buffer.copy_(source_buffer.detach())
    return max_diff


def ema_schedule(
    step: int,
    max_steps: int,
    *,
    start: float = 0.99,
    end: float = 0.999,
) -> float:
    """Linear EMA decay schedule by optimizer step."""

    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if not (0.0 <= start <= 1.0 and 0.0 <= end <= 1.0):
        raise ValueError("EMA start/end must be in [0, 1]")
    progress = min(1.0, max(0.0, float(step) / float(max_steps)))
    return float(start + (end - start) * progress)


def ema_after_step(
    target: Any,
    source: Any,
    *,
    step: int,
    max_steps: int,
    start: float = 0.99,
    end: float = 0.999,
) -> dict[str, Any]:
    """Update EMA after a successful optimizer step and report decay."""

    decay = ema_schedule(step, max_steps, start=start, end=end)
    max_diff = ema_update(target, source, decay)
    return {
        "step": int(step),
        "decay": decay,
        "max_parameter_change": max_diff,
        "updated": True,
    }


def ema_update_on_success(
    target: Any,
    source: Any,
    *,
    successful: bool,
    step: int,
    max_steps: int,
    start: float = 0.99,
    end: float = 0.999,
) -> dict[str, Any]:
    """Skip EMA update entirely when an optimizer step failed/was skipped."""

    if not successful:
        return {
            "step": int(step),
            "decay": None,
            "max_parameter_change": 0.0,
            "updated": False,
        }
    return ema_after_step(
        target,
        source,
        step=step,
        max_steps=max_steps,
        start=start,
        end=end,
    )


__all__ = [
    "copy_parameters_exact",
    "ema_after_step",
    "ema_schedule",
    "ema_update",
    "ema_update_on_success",
    "freeze_module",
]
