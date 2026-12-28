from __future__ import annotations

import numpy as np
import pytest

from mjepa.exceptions import ConfigError
from mjepa.profiles import (
    EMBEDDING_DIM,
    IDENTITY_DROPOUT_RATE,
    apply_identity_dropout,
    build_state_profiles,
    encode_asset_ids,
    fit_asset_vocabulary,
    fit_kmeans_states,
    frozen_feature_embedding,
    leave_one_asset_out,
    predict_states,
)


def _surface(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    surface = rng.normal(size=(2, 16, 8, 16)).astype(np.float32)
    mask = rng.random(size=surface.shape) > 0.3
    surface = np.where(mask, surface, 0.0).astype(np.float32)
    context = rng.normal(size=(12,)).astype(np.float32)
    context_mask = rng.random(size=(12,)) > 0.2
    context = np.where(context_mask, context, 0.0).astype(np.float32)
    return surface, mask, context, context_mask


def test_frozen_embedding_deterministic_shape_and_all_missing_finite() -> None:
    surface, mask, context, context_mask = _surface(1)
    first = frozen_feature_embedding(surface, mask, context, context_mask)
    second = frozen_feature_embedding(surface, mask, context, context_mask)
    assert first.shape == (EMBEDDING_DIM,)
    assert first.dtype == np.float32
    assert np.array_equal(first, second)
    assert np.all(np.isfinite(first))
    empty_surface = np.zeros_like(surface)
    empty_mask = np.zeros_like(mask, dtype=bool)
    empty_context = np.zeros_like(context)
    empty_context_mask = np.zeros_like(context_mask, dtype=bool)
    empty = frozen_feature_embedding(
        empty_surface, empty_mask, empty_context, empty_context_mask
    )
    assert np.all(np.isfinite(empty))
    # Changing future array inputs on a copy does not mutate prior embedding.
    changed = surface.copy()
    changed[0, 0, 0, 0] = 123.0
    changed_mask = mask.copy()
    changed_mask[0, 0, 0, 0] = True
    assert not np.array_equal(
        first, frozen_feature_embedding(changed, changed_mask, context, context_mask)
    )
    with pytest.raises(ConfigError, match="shape"):
        frozen_feature_embedding(np.zeros((1, 1, 1, 1)), mask, context, context_mask)
    with pytest.raises(ConfigError, match="shape"):
        frozen_feature_embedding(surface, mask, np.zeros(11), context_mask)


def test_asset_vocabulary_unknown_reserved_identity_dropout_and_lao() -> None:
    vocab = fit_asset_vocabulary(["SYN_B", "SYN_A", "SYN_B"])
    assert vocab["unknown_id"] == 0
    assert vocab["assets"] == {"SYN_A": 1, "SYN_B": 2}
    ids = encode_asset_ids(["SYN_A", "UNKNOWN", "SYN_B"], vocab)
    assert ids.tolist() == [1, 0, 2]
    assert vocab["vocab_hash"] == fit_asset_vocabulary(["SYN_A", "SYN_B"])["vocab_hash"]
    first = apply_identity_dropout([1, 2, 1, 2, 1, 2, 1, 2, 1, 2], rate=0.1, seed=42)
    second = apply_identity_dropout([1, 2, 1, 2, 1, 2, 1, 2, 1, 2], rate=0.1, seed=42)
    assert np.array_equal(first, second)
    assert np.all((first >= 0) & (first <= 2))
    unknown = apply_identity_dropout([0, 0, 0], rate=0.5, seed=42)
    assert np.all(unknown == 0)
    assert IDENTITY_DROPOUT_RATE == 0.1
    with pytest.raises(ConfigError, match="rate"):
        apply_identity_dropout([1], rate=1.5)
    with pytest.raises(ConfigError, match="non-negative"):
        apply_identity_dropout([-1])
    samples = [
        {"asset_id": "SYN_A", "value": 1},
        {"asset_id": "SYN_B", "value": 2},
        {"asset_id": "SYN_A", "value": 3},
    ]
    excluded = leave_one_asset_out(samples, "SYN_A")
    assert len(excluded) == 1
    assert excluded[0]["asset_id"] == "SYN_B"


def test_train_only_kmeans_hash_predictions_and_profile_stats() -> None:
    rng = np.random.default_rng(42)
    train = rng.normal(size=(64, EMBEDDING_DIM))
    first = fit_kmeans_states(train, k=8, seed=42)
    second = fit_kmeans_states(train, k=8, seed=42)
    assert first["fit_hash"] == second["fit_hash"]
    assert first["k"] == 8
    assert first["train_labels"].shape == (64,)
    assert len(set(first["train_labels"].tolist())) <= 8
    np.testing.assert_allclose(first["centers"], second["centers"])
    # Future/eval rows are not passed to fit; adding them cannot alter the fit.
    future = rng.normal(loc=100.0, size=(16, EMBEDDING_DIM))
    third = fit_kmeans_states(np.vstack([train, future]), k=8, seed=42)
    assert third["fit_hash"] != first["fit_hash"]
    labels, distances = predict_states(
        np.vstack([train[:2], np.zeros(EMBEDDING_DIM)]), first
    )
    assert labels.shape == (3,)
    assert distances.shape == (3,)
    assert np.all(np.isfinite(distances))
    assert np.all(np.isfinite(first["centers"]))
    with pytest.raises(ConfigError, match="128"):
        fit_kmeans_states(np.zeros((64, 127)))
    with pytest.raises(ConfigError, match="insufficient"):
        fit_kmeans_states(np.zeros((4, EMBEDDING_DIM)), k=8)

    profiles = build_state_profiles(
        state_labels=first["train_labels"],
        embeddings=train,
        labels=[],
        train_asset_ids=["SYN_A"] * 32 + ["SYN_B"] * 32,
        state_model=first,
        train_hash="a" * 64,
        aligned_ys=[float(index) for index in range(64)],
    )
    assert profiles["source_counts"]["training_embeddings"] == 64
    assert profiles["source_counts"]["assets"] == 2
    assert sum(
        item["train_count"] for item in profiles["state_stats"].values()
    ) == 64
    assert sum(
        item["occupancy"] for item in profiles["state_stats"].values()
    ) == pytest.approx(1.0)
    for item in profiles["state_stats"].values():
        assert "observed_Y_H_mean" in item
        assert "personality" not in str(item).lower()
    hand = build_state_profiles(
        state_labels=np.asarray([0, 0, 1, 1]),
        embeddings=np.zeros((4, EMBEDDING_DIM)),
        labels=[],
        train_asset_ids=["SYN_A"] * 4,
        state_model=first,
        train_hash="b" * 64,
        aligned_ys=[1.0, 3.0, 10.0, 10.0],
    )
    assert hand["state_stats"]["0"]["observed_Y_H_mean"] == pytest.approx(2.0)
    assert hand["state_stats"]["0"]["observed_Y_H_std"] == pytest.approx(1.0)
    assert hand["state_stats"]["1"]["observed_Y_H_mean"] == pytest.approx(10.0)
