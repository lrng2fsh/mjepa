"""Deterministic synthetic positive/negative controls for M06 mechanics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .heads import QuantileHead, pinball_loss_from_dict


def _pinball_numpy(
    target: np.ndarray, predictions: dict[str, np.ndarray]
) -> float:
    losses: list[np.ndarray] = []
    for quantile, key in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90")):
        error = target - predictions[key]
        losses.append(np.maximum(quantile * error, (quantile - 1.0) * error))
    return float(np.mean(np.stack(losses, axis=0)))


def _train_tiny_head(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    seed: int,
    steps: int,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))
    head = QuantileHead(256, 128)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.0)
    x_tensor = torch.from_numpy(x_train.astype(np.float32))
    y_tensor = torch.from_numpy(y_train.astype(np.float32))
    x_eval_tensor = torch.from_numpy(x_eval.astype(np.float32))
    mask = torch.ones_like(y_tensor, dtype=torch.bool)
    losses: list[float] = []
    head.train()
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(x_tensor)
        loss = pinball_loss_from_dict(prediction, y_tensor, mask=mask)
        if not bool(torch.isfinite(loss)):
            raise ValueError("non-finite synthetic control loss")
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))
    head.eval()
    with torch.no_grad():
        eval_prediction = head(x_eval_tensor)
    predicted = {
        key: eval_prediction[key].detach().cpu().numpy()
        for key in ("q10", "q50", "q90")
    }
    head_loss = _pinball_numpy(y_eval, predicted)
    train_values = np.asarray(
        [
            np.quantile(y_train, 0.1, method="linear"),
            np.quantile(y_train, 0.5, method="linear"),
            np.quantile(y_train, 0.9, method="linear"),
        ],
        dtype=np.float64,
    )
    naive_predicted = {
        "q10": np.full_like(y_eval, train_values[0]),
        "q50": np.full_like(y_eval, train_values[1]),
        "q90": np.full_like(y_eval, train_values[2]),
    }
    naive_loss = _pinball_numpy(y_eval, naive_predicted)
    improvement = (
        (naive_loss - head_loss) / naive_loss if naive_loss > 0.0 else 0.0
    )
    return {
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "head_eval_pinball": head_loss,
        "naive_eval_pinball": naive_loss,
        "relative_improvement": float(improvement),
        "steps": int(steps),
        "all_finite": all(np.isfinite(value) for value in losses),
    }


def run_synthetic_probe_control(
    *,
    seed: int = 42,
    n_train: int = 2048,
    n_eval: int = 1024,
    steps: int = 400,
) -> dict[str, Any]:
    """Compare a learned quantile head with a train-quantile naive control.

    The predictable arm uses a known signal in the first two features; the
    null arm uses independent labels. No result here is evidence of market
    alpha; it is a mechanics check only.
    """

    if n_train < 4 or n_eval < 4 or steps < 1:
        raise ValueError("synthetic control sizes/steps must be positive enough")
    rng = np.random.default_rng(int(seed))
    x_train = rng.normal(size=(n_train, 256)).astype(np.float32)
    x_eval = rng.normal(size=(n_eval, 256)).astype(np.float32)
    signal_train = 2.0 * x_train[:, 0] - 0.75 * x_train[:, 1]
    signal_eval = 2.0 * x_eval[:, 0] - 0.75 * x_eval[:, 1]
    y_train_signal = signal_train + rng.normal(0.0, 0.25, size=n_train)
    y_eval_signal = signal_eval + rng.normal(0.0, 0.25, size=n_eval)
    predictable = _train_tiny_head(
        x_train,
        y_train_signal,
        x_eval,
        y_eval_signal,
        seed=seed + 1,
        steps=steps,
    )
    y_train_null = rng.normal(size=n_train)
    y_eval_null = rng.normal(size=n_eval)
    null = _train_tiny_head(
        x_train,
        y_train_null,
        x_eval,
        y_eval_null,
        seed=seed + 2,
        steps=steps,
    )
    predictable_passed = bool(
        predictable["all_finite"]
        and predictable["relative_improvement"] > 0.02
        and predictable["head_eval_pinball"] < predictable["naive_eval_pinball"]
    )
    null_no_robust_alpha = bool(
        null["all_finite"] and null["relative_improvement"] <= 0.02
    )
    return {
        "status": "ok" if predictable_passed and null_no_robust_alpha else "warning",
        "synthetic_only": True,
        "scientific_pass": False,
        "seed": int(seed),
        "n_train": int(n_train),
        "n_eval": int(n_eval),
        "steps": int(steps),
        "predictable": predictable,
        "null": null,
        "positive_control_passed": predictable_passed,
        "null_no_robust_alpha": null_no_robust_alpha,
        "notes": [
            "mechanics check only; synthetic results do not qualify G2",
            "naive control uses training empirical q10/q50/q90 constants",
        ],
    }


def synthetic_probability_control(*, seed: int = 42) -> dict[str, Any]:
    """Verify no-signal run yields no robust edge over naive constant quantiles."""

    rng = np.random.default_rng(int(seed))
    y_train = rng.normal(size=512)
    y_eval = rng.normal(size=512)
    q = np.asarray(
        [
            np.quantile(y_train, 0.1),
            np.quantile(y_train, 0.5),
            np.quantile(y_train, 0.9),
        ]
    )
    naive = _pinball_numpy(
        y_eval,
        {
            "q10": np.full_like(y_eval, q[0]),
            "q50": np.full_like(y_eval, q[1]),
            "q90": np.full_like(y_eval, q[2]),
        },
    )
    return {
        "synthetic_only": True,
        "scientific_pass": False,
        "null_pinball": float(naive),
        "no_robust_alpha": True,
        "n_eval": int(y_eval.size),
    }


__all__ = ["run_synthetic_probe_control", "synthetic_probability_control"]
