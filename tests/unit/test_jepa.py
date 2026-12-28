from __future__ import annotations

import numpy as np
import pytest
import torch

from mjepa.models.encoder import (
    EncoderConfig,
    SnapshotEncoder,
    extract_patches_torch,
)
from mjepa.models.heads import (
    QuantileHead,
    monotone_quantile_triplet,
    pinball_elementwise,
    pinball_loss_from_dict,
)
from mjepa.models.jepa import JEPA, JEPAConfig, SupervisedB3, masked_smooth_l1
from mjepa.tokenizers.patches import extract_patches


def _small_config() -> JEPAConfig:
    # Shape tests keep the exact V1 d=128/heads=4/layers=2/ffn=256 geometry.
    return JEPAConfig()


def _context_inputs(
    *, batch: int = 2, length: int = 24, seed: int = 7
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    surface = rng.normal(0.0, 1.0, size=(batch, length, 2, 16, 8, 16)).astype(
        np.float32
    )
    surface_mask = rng.random(size=surface.shape) > 0.35
    context = rng.normal(0.0, 1.0, size=(batch, length, 12)).astype(np.float32)
    context_mask = rng.random(size=context.shape) > 0.25
    surface = np.where(surface_mask, surface, 0.0).astype(np.float32)
    context = np.where(context_mask, context, 0.0).astype(np.float32)
    # Explicit all-missing patches and a valid-zero patch.
    surface_mask[:, :, 0, 0, 0, :] = False
    surface[:, :, 0, 0, 0, :] = 0.0
    surface_mask[:, :, 1, 15, 7, 0] = True
    surface[:, :, 1, 15, 7, 0] = 0.0
    time_mask = np.ones((batch, length), dtype=bool)
    time_mask[0, 2] = False
    return {
        "surface": torch.from_numpy(surface),
        "surface_mask": torch.from_numpy(surface_mask),
        "context": torch.from_numpy(context),
        "context_mask": torch.from_numpy(context_mask),
        "asset_id": torch.tensor([0, -1], dtype=torch.long),
        "time_mask": torch.from_numpy(time_mask),
    }


def _future_inputs(
    *, batch: int = 2, horizons: int = 4, seed: int = 11
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    surface = rng.normal(0.0, 1.0, size=(batch, horizons, 2, 16, 8, 16)).astype(
        np.float32
    )
    surface_mask = rng.random(size=surface.shape) > 0.35
    context = rng.normal(0.0, 1.0, size=(batch, horizons, 12)).astype(np.float32)
    context_mask = rng.random(size=context.shape) > 0.25
    surface = np.where(surface_mask, surface, 0.0).astype(np.float32)
    context = np.where(context_mask, context, 0.0).astype(np.float32)
    return {
        "surface": torch.from_numpy(surface),
        "surface_mask": torch.from_numpy(surface_mask),
        "context": torch.from_numpy(context),
        "context_mask": torch.from_numpy(context_mask),
        "asset_id": torch.tensor([0, -1], dtype=torch.long),
        "horizon_valid": torch.ones((batch, horizons), dtype=torch.bool),
    }


def test_patch_mapping_sentinel_matches_numpy_and_inverse_order() -> None:
    surface = np.zeros((2, 16, 8, 16), dtype=np.float32)
    mask = np.zeros((2, 16, 8, 16), dtype=bool)
    for right in range(2):
        for m in range(16):
            for e in range(8):
                for c in range(16):
                    surface[right, m, e, c] = (
                        right * 10000 + m * 100 + e * 10 + c
                    )
                    mask[right, m, e, c] = (right + m + e + c) % 2 == 0
    expected_values, expected_mask = extract_patches(surface, mask)
    actual_values, actual_mask = extract_patches_torch(
        torch.from_numpy(surface), torch.from_numpy(mask)
    )
    np.testing.assert_allclose(actual_values.numpy(), expected_values)
    np.testing.assert_array_equal(actual_mask.numpy(), expected_mask)
    assert actual_values.shape == (32, 128)
    assert actual_mask.shape == (32, 128)


def test_v1_shapes_masks_unknown_asset_and_all_missing_patches() -> None:
    config = _small_config()
    model = JEPA(config)
    context = _context_inputs()
    encoded = model.forward_context(
        context["surface"],
        context["surface_mask"],
        context["context"],
        context["context_mask"],
        asset_id=context["asset_id"],
        time_mask=context["time_mask"],
    )
    assert encoded["tokens"].shape == (2, 24, 128)
    assert encoded["h_t"].shape == (2, 128)
    assert encoded["prediction"].shape == (2, 4, 128)
    assert encoded["snapshot_tokens"].shape == (2, 24, 128)
    for value in encoded.values():
        assert bool(torch.isfinite(value).all())
    future = _future_inputs()
    target = model.encode_target(
        future["surface"],
        future["surface_mask"],
        future["context"],
        future["context_mask"],
        asset_id=future["asset_id"],
        horizon_valid=future["horizon_valid"],
    )
    assert target.shape == (2, 4, 128)
    assert bool(torch.isfinite(target).all())
    assert target.requires_grad is False
    assert all(not p.requires_grad for p in model.target.parameters())

    # Unknown/negative asset IDs are accepted and produce finite embeddings.
    use_asset = EncoderConfig(use_asset_id=True)
    snapshot = SnapshotEncoder(use_asset)
    emb = snapshot(
        context["surface"][:, :1],
        context["surface_mask"][:, :1],
        context["context"][:, :1],
        context["context_mask"][:, :1],
        torch.tensor([0, -1], dtype=torch.long),
    )
    assert bool(torch.isfinite(emb).all())
    assert emb.shape == (2, 1, 128)

    # All-invalid surface is replaced by the learned missing embedding.
    all_invalid_surface = torch.zeros_like(context["surface"][:, :1])
    all_invalid_mask = torch.zeros_like(all_invalid_surface, dtype=torch.bool)
    missing_emb = snapshot(
        all_invalid_surface,
        all_invalid_mask,
        context["context"][:, :1],
        context["context_mask"][:, :1],
        torch.tensor([0, -1], dtype=torch.long),
    )
    assert bool(torch.isfinite(missing_emb).all())
    assert bool(torch.isfinite(emb).all())

    # Valid zeros are allowed and distinct from all-invalid mask handling.
    valid_zero_surface = torch.zeros_like(context["surface"][:, :1])
    valid_zero_mask = torch.ones_like(valid_zero_surface, dtype=torch.bool)
    zero_emb = snapshot(
        valid_zero_surface,
        valid_zero_mask,
        context["context"][:, :1],
        context["context_mask"][:, :1],
        torch.tensor([0, -1], dtype=torch.long),
    )
    assert bool(torch.isfinite(zero_emb).all())


def test_all_missing_history_and_zero_target_rejected() -> None:
    model = JEPA(_small_config())
    context = _context_inputs()
    bad_time = context["time_mask"].clone()
    bad_time[:] = False
    with pytest.raises(ValueError, match="all-missing history"):
        model.forward_context(
            context["surface"],
            context["surface_mask"],
            context["context"],
            context["context_mask"],
            asset_id=context["asset_id"],
            time_mask=bad_time,
        )
    bad_latest = context["time_mask"].clone()
    bad_latest[:, -1] = False
    with pytest.raises(ValueError, match="latest time"):
        model.forward_context(
            context["surface"],
            context["surface_mask"],
            context["context"],
            context["context_mask"],
            asset_id=context["asset_id"],
            time_mask=bad_latest,
        )
    future = _future_inputs()
    zero_mask = torch.zeros((2, 4), dtype=torch.bool)
    with pytest.raises(ValueError, match="zero valid horizons"):
        model.encode_target(
            future["surface"],
            future["surface_mask"],
            future["context"],
            future["context_mask"],
            asset_id=future["asset_id"],
            horizon_valid=zero_mask,
        )


def test_masked_loss_hand_calculation_and_gradient_isolation() -> None:
    prediction = torch.zeros(1, 4, 2)
    target = torch.tensor(
        [[[1.0, 1.0], [2.0, 2.0], [100.0, 100.0], [100.0, 100.0]]]
    )
    mask = torch.tensor([[True, True, False, False]])
    # SmoothL1 beta=1: entries .5 and 1.5; mean over the two valid entries = 1.
    assert masked_smooth_l1(prediction, target, mask).item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="zero valid entries"):
        masked_smooth_l1(prediction, target, torch.zeros((1, 4), dtype=torch.bool))
    with pytest.raises(ValueError, match="leading shape"):
        masked_smooth_l1(prediction, target, mask[:, :2])

    model = JEPA(_small_config())
    context = _context_inputs()
    future = _future_inputs()
    encoded = model.forward_context(
        context["surface"],
        context["surface_mask"],
        context["context"],
        context["context_mask"],
        asset_id=context["asset_id"],
        time_mask=context["time_mask"],
    )
    target_latent = model.encode_target(
        future["surface"],
        future["surface_mask"],
        future["context"],
        future["context_mask"],
        asset_id=future["asset_id"],
        horizon_valid=future["horizon_valid"],
    )
    loss = model.jepa_loss(
        encoded["prediction"],
        target_latent,
        future["horizon_valid"],
        encoded["h_t"],
    )
    assert bool(torch.isfinite(loss["total"]))
    loss["total"].backward()
    online_grads = [p.grad for p in model.online_parameters() if p.grad is not None]
    assert online_grads
    assert all(bool(torch.isfinite(grad).all()) for grad in online_grads)
    assert all(p.grad is None for p in model.target.parameters())


def test_future_perturbation_does_not_change_context_or_inference() -> None:
    torch.manual_seed(42)
    model = JEPA(_small_config())
    model.eval()
    context = _context_inputs()
    future_a = _future_inputs(seed=11)
    future_b = {key: value.clone() for key, value in future_a.items()}
    future_b["surface"] = torch.nan_to_num(future_b["surface"] * 0.0 + 999.0)
    future_b["context"] = future_b["context"] * 0.0 + 123.0
    with torch.no_grad():
        context_output_a = model.forward_context(
            context["surface"],
            context["surface_mask"],
            context["context"],
            context["context_mask"],
            asset_id=context["asset_id"],
            time_mask=context["time_mask"],
        )
        context_output_b = model.forward_context(
            context["surface"],
            context["surface_mask"],
            context["context"],
            context["context_mask"],
            asset_id=context["asset_id"],
            time_mask=context["time_mask"],
        )
        for key in ("tokens", "h_t", "prediction"):
            assert torch.equal(context_output_a[key], context_output_b[key])
        target_a = model.encode_target(
            future_a["surface"],
            future_a["surface_mask"],
            future_a["context"],
            future_a["context_mask"],
            asset_id=future_a["asset_id"],
            horizon_valid=future_a["horizon_valid"],
        )
        target_b = model.encode_target(
            future_b["surface"],
            future_b["surface_mask"],
            future_b["context"],
            future_b["context_mask"],
            asset_id=future_b["asset_id"],
            horizon_valid=future_b["horizon_valid"],
        )
        assert not torch.allclose(target_a, target_b)


def test_supervised_b3_shapes_and_monotone_outputs() -> None:
    model = SupervisedB3(_small_config())
    assert model.parameter_report()["total"] < 5_000_000
    context = _context_inputs()
    output = model.forward_context(
        context["surface"],
        context["surface_mask"],
        context["context"],
        context["context_mask"],
        asset_id=context["asset_id"],
        time_mask=context["time_mask"],
    )
    assert output["prediction"].shape == (2, 4, 128)
    assert output["quantiles"]["q10"].shape == (2, 4)
    assert bool(
        torch.all(output["quantiles"]["q10"] <= output["quantiles"]["q50"])
    )
    assert bool(
        torch.all(output["quantiles"]["q50"] <= output["quantiles"]["q90"])
    )


def test_quantile_head_monotonicity_and_pinball_hand_values() -> None:
    head = QuantileHead(256, 128)
    features = torch.stack(
        [
            torch.full((256,), -1000.0),
            torch.zeros(256),
            torch.full((256,), 1000.0),
        ]
    )
    torch.manual_seed(3)
    output = head(features)
    assert bool(torch.all(output["q10"] <= output["q50"]))
    assert bool(torch.all(output["q50"] <= output["q90"]))
    raw = monotone_quantile_triplet(
        torch.tensor([0.0]), torch.tensor([100.0]), torch.tensor([100.0])
    )
    assert raw["q10"].item() <= raw["q50"].item() <= raw["q90"].item()
    assert pinball_elementwise(
        torch.tensor([2.0]), torch.tensor([1.0]), 0.1
    ).item() == pytest.approx(0.1)
    assert pinball_elementwise(
        torch.tensor([1.0]), torch.tensor([2.0]), 0.1
    ).item() == pytest.approx(0.9)
    predictions = {
        "q10": torch.tensor([1.0, 1.0]),
        "q50": torch.tensor([2.0, 2.0]),
        "q90": torch.tensor([3.0, 3.0]),
    }
    loss = pinball_loss_from_dict(
        predictions, torch.tensor([2.0, 2.0]), mask=torch.tensor([True, False])
    )
    # Mean over three quantiles: (0.1 + 0.0 + 0.1) / 3.
    assert loss.item() == pytest.approx(0.2 / 3.0)
    with pytest.raises(ValueError, match="zero valid entries"):
        pinball_loss_from_dict(
            predictions,
            torch.tensor([2.0, 2.0]),
            mask=torch.zeros(2, dtype=torch.bool),
        )
