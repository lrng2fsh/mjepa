from __future__ import annotations

import pytest
import torch

from mjepa.models.ema import (
    copy_parameters_exact,
    ema_after_step,
    ema_schedule,
    ema_update,
    ema_update_on_success,
    freeze_module,
)
from mjepa.models.encoder import SnapshotEncoder
from mjepa.models.jepa import JEPA, JEPAConfig


def test_exact_copy_and_frozen_target_excluded_from_optimizer() -> None:
    torch.manual_seed(42)
    model = JEPA(JEPAConfig())
    max_diff = copy_parameters_exact(model.target.snapshot, model.online)
    assert max_diff == 0.0
    for target_param, online_param in zip(
        model.target.parameters(), model.online.parameters(), strict=True
    ):
        assert torch.equal(target_param, online_param)
        assert target_param.requires_grad is False
    optimizer = torch.optim.AdamW(
        model.online_parameters(), lr=0.001, weight_decay=0.0
    )
    optimizer_param_ids = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }
    assert all(id(param) not in optimizer_param_ids for param in model.target.parameters())
    assert all(id(param) in optimizer_param_ids for param in model.online_parameters())


def test_ema_exact_elementwise_after_simulated_update_and_schedule() -> None:
    torch.manual_seed(7)
    config = JEPAConfig()
    model = JEPA(config)
    target_before = {
        name: parameter.detach().clone()
        for name, parameter in model.target.snapshot.named_parameters()
    }
    # Deterministic simulated optimizer update on all online parameters.
    with torch.no_grad():
        for index, parameter in enumerate(model.online.parameters()):
            parameter.add_(0.01 * float(index + 1))
    decay = 0.9
    ema_update(model.target.snapshot, model.online, decay)
    for (name, target_param), online_param in zip(
        model.target.snapshot.named_parameters(),
        model.online.parameters(),
        strict=True,
    ):
        expected = decay * target_before[name] + (1.0 - decay) * online_param.detach()
        assert torch.allclose(target_param, expected, atol=1e-7, rtol=0.0)

    assert ema_schedule(0, 100, start=0.99, end=0.999) == pytest.approx(0.99)
    assert ema_schedule(100, 100, start=0.99, end=0.999) == pytest.approx(0.999)
    assert ema_schedule(50, 100, start=0.99, end=0.999) == pytest.approx(0.9945)
    with pytest.raises(ValueError, match="decay"):
        ema_update(model.target.snapshot, model.online, 1.2)
    with pytest.raises(ValueError, match="max_steps"):
        ema_schedule(1, 0)


def test_skipped_step_leaves_target_unchanged() -> None:
    torch.manual_seed(11)
    model = JEPA(JEPAConfig())
    snapshot = {
        name: parameter.detach().clone()
        for name, parameter in model.target.snapshot.named_parameters()
    }
    with torch.no_grad():
        for parameter in model.online.parameters():
            parameter.add_(0.25)
    skipped = ema_update_on_success(
        model.target.snapshot,
        model.online,
        successful=False,
        step=3,
        max_steps=10,
    )
    assert skipped["updated"] is False
    assert skipped["decay"] is None
    assert skipped["max_parameter_change"] == 0.0
    for name, parameter in model.target.snapshot.named_parameters():
        assert torch.equal(parameter, snapshot[name])

    applied = ema_after_step(
        model.target.snapshot, model.online, step=3, max_steps=10
    )
    assert applied["updated"] is True
    assert applied["decay"] == pytest.approx(ema_schedule(3, 10))
    assert applied["max_parameter_change"] > 0.0
    assert any(
        not torch.equal(parameter, snapshot[name])
        for name, parameter in model.target.snapshot.named_parameters()
    )


def test_target_dropout_off_and_freeze_helper() -> None:
    torch.manual_seed(3)
    config = JEPAConfig()
    model = JEPA(config)
    model.train()
    assert model.training is True
    assert model.target.training is False
    snapshot = SnapshotEncoder(config.encoder)
    freeze_module(snapshot)
    assert snapshot.training is False
    assert all(not p.requires_grad for p in snapshot.parameters())
    # Target snapshot is deterministic in eval mode without dropout modules.
    data = torch.randn(2, 2, 16, 8, 16)
    mask = torch.ones_like(data, dtype=torch.bool)
    context = torch.randn(2, 12)
    context_mask = torch.ones_like(context, dtype=torch.bool)
    model.target.eval()
    first = model.target(data, mask, context, context_mask, torch.tensor([0, 1]))
    second = model.target(data, mask, context, context_mask, torch.tensor([0, 1]))
    assert torch.equal(first, second)
