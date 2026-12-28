from __future__ import annotations

import numpy as np
import torch

from mjepa.jepa_real_test import (
    MaskedJEPA,
    SequenceSet,
    SupervisedB3,
    _conformal_adjust,
    _pinball_loss,
    _predict,
    _pretrain_jepa,
    _train_supervised,
)


def _small_dataset(n: int = 32, seed: int = 0) -> SequenceSet:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((n, 12, 21), generator=generator)
    y = 0.2 * x[:, -1, 0] + 0.1 * torch.randn((n,), generator=generator)
    assets = ["SPY"] * (n // 2) + ["QQQ"] * (n - n // 2)
    decisions = [torch.tensor(0).item()] * n
    sessions = ["2024-01-02"] * n
    from datetime import UTC, datetime

    decision_times = [datetime(2024, 1, 2, 15, 0, tzinfo=UTC)] * n
    del decisions
    return SequenceSet(x=x, y=y, assets=assets, decision_ts=decision_times, sessions=sessions)


def test_small_jepa_b3_shapes_and_monotone_quantiles() -> None:
    dataset = _small_dataset()
    b3 = SupervisedB3(int(dataset.x.shape[-1]))
    pred = b3(dataset.x)
    assert pred.shape == (len(dataset), 3)
    assert torch.all(pred[:, 0] <= pred[:, 1] + 1e-6)
    assert torch.all(pred[:, 1] <= pred[:, 2] + 1e-6)
    assert np.isfinite(_pinball_loss(pred, dataset.y).item())
    jepa = MaskedJEPA(int(dataset.x.shape[-1]))
    context = jepa.context_outputs(dataset.x)
    target = jepa.target_outputs(dataset.x)
    assert context.shape == target.shape == (len(dataset), 12, 64)
    jepa.ema_update(0.9)
    _, history = _pretrain_jepa(dataset, seed=42, epochs=1, learning_rate=1e-3)
    assert len(history) == 1 and np.isfinite(history[0])


def test_supervised_training_and_conformal_adjust_finite() -> None:
    train = _small_dataset(32, 1)
    val = _small_dataset(12, 2)
    model, history = _train_supervised(
        train, val, seed=42, epochs=1, learning_rate=1e-3
    )
    assert len(history) == 1
    preds = _predict(model, val)
    assert preds.shape == (len(val), 3)
    assert np.all(np.isfinite(preds))
    cal_assets = ["SPY", "SPY", "QQQ", "QQQ"]
    cal_y = np.asarray([0.0, 0.2, 0.1, 0.3])
    cal_pred = np.asarray(
        [
            [-0.2, 0.0, 0.2],
            [0.0, 0.2, 0.4],
            [-0.1, 0.1, 0.3],
            [0.1, 0.3, 0.5],
        ]
    )
    adjusted, params = _conformal_adjust(
        cal_pred, cal_y, cal_assets, cal_pred, cal_assets
    )
    assert adjusted.shape == cal_pred.shape
    assert np.all(adjusted[:, 0] <= adjusted[:, 1] + 1e-9)
    assert np.all(adjusted[:, 1] <= adjusted[:, 2] + 1e-9)
    assert set(params) == {"SPY", "QQQ"}
    assert all(item["calibration_n"] == 2 for item in params.values())
