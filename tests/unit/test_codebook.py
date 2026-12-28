from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from mjepa.exceptions import ConfigError
from mjepa.tokenizers.bins import HumanBins, fit_human_bins
from mjepa.tokenizers.codebook import (
    CodebookModel,
    fit_codebook,
    fit_codebook_vectors,
    load_codebook,
    patch_vectors,
    save_codebook,
)
from mjepa.tokenizers.patches import PAD_ID, PATCH_NUMERIC_WIDTH, UNK_ID
from mjepa.tokenizers.pipeline import _group_training_samples


def _cluster_patches(
    *, count: int = 12, patch_count: int = 32, include_invalid: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    values = np.zeros((count, patch_count, PATCH_NUMERIC_WIDTH), dtype=np.float32)
    mask = np.ones_like(values, dtype=bool)
    for index in range(count):
        cluster = index % 2
        values[index] = cluster * 5.0 + rng.normal(0.0, 0.01, values[index].shape)
    if include_invalid:
        mask[0, 0, :] = False
        values[0, 0, :] = 0.0
        mask[0, 1, :] = False
        values[0, 1, :] = 0.0
        # Only the cell-count channel is not an economics-relevant patch.
        mask[0, 2, :] = False
        values[0, 2, :] = 0.0
        mask[0, 2, 13] = True
    return values, mask


def test_patch_vectors_mask_weight_zero_invalid_and_validation() -> None:
    values = np.full((2, PATCH_NUMERIC_WIDTH), 7.0, dtype=np.float64)
    mask = np.zeros((2, PATCH_NUMERIC_WIDTH), dtype=bool)
    mask[0, :16] = True
    mask[1, 0] = True
    values[0, 16:] = 999.0
    vectors, valid = patch_vectors(values, mask, mask_weight=0.25)
    assert vectors.shape == (2, 256)
    assert valid.tolist() == [True, True]
    np.testing.assert_allclose(vectors[0, :16], 7.0)
    np.testing.assert_allclose(vectors[0, 16:128], 0.0)
    np.testing.assert_allclose(vectors[0, 128:144], 0.25)
    np.testing.assert_allclose(vectors[0, 144:], 0.0)
    np.testing.assert_allclose(vectors[1, 128], 0.25)
    assert np.all(np.isfinite(vectors))

    only_count = np.zeros((1, PATCH_NUMERIC_WIDTH), dtype=bool)
    only_count[0, 13] = True
    _, valid_count = patch_vectors(np.zeros_like(only_count, dtype=float), only_count)
    assert valid_count.tolist() == [False]

    with pytest.raises(ValueError, match="non-finite"):
        patch_vectors(np.full((1, 128), np.nan), np.ones((1, 128), dtype=bool))
    with pytest.raises(ValueError, match="invalid patch values"):
        patch_vectors(np.zeros((1, 127)), np.zeros((1, 127), dtype=bool))
    with pytest.raises(ValueError, match="mask_weight"):
        patch_vectors(np.zeros((1, 128)), np.ones((1, 128), dtype=bool), mask_weight=0)


def test_deterministic_fit_hash_save_load_and_feature_version() -> None:
    patches, mask = _cluster_patches()
    first = fit_codebook(patches, mask, k=4, seed=42, max_patches=200)
    second = fit_codebook(patches, mask, k=4, seed=42, max_patches=200)
    assert first.k == 4
    assert first.version == "kmeans-v1"
    assert first.pad_id == PAD_ID and first.unk_id == UNK_ID
    assert first.fit_hash == second.fit_hash
    np.testing.assert_allclose(first.centroids, second.centroids)
    assert len(first.fit_hash) == 64
    assert first.diagnostics["k_effective"] == 4
    assert first.diagnostics["selected_patches"] > 0
    assert "usage_counts" in first.diagnostics
    assert "entropy" in first.diagnostics
    assert "distortion_mean_distance" in first.diagnostics
    assert "mask_coverage_mean" in first.diagnostics
    assert "ood_fraction" in first.diagnostics
    assert "dead_codes" in first.diagnostics

    other_version = fit_codebook(
        patches, mask, k=4, seed=42, max_patches=200, feature_version="surface-v2"
    )
    assert other_version.fit_hash != first.fit_hash
    assert other_version.feature_version == "surface-v2"


def test_codebook_round_trip_and_transform_shapes(tmp_path: Path) -> None:
    patches, mask = _cluster_patches()
    codebook = fit_codebook(patches, mask, k=4, seed=42, max_patches=200)
    saved = save_codebook(tmp_path / "cb", codebook)
    loaded = load_codebook(tmp_path / "cb")
    assert loaded.fit_hash == codebook.fit_hash
    assert loaded.to_dict()["fit_hash"] == saved["fit_hash"]
    np.testing.assert_allclose(loaded.centroids, codebook.centroids)

    ids, distances = loaded.transform(patches, mask)
    assert ids.shape == (patches.shape[0], patches.shape[1])
    assert distances.shape == ids.shape
    assert np.all(np.isfinite(distances))
    batch_ids, _ = loaded.transform(patches[:2, None], mask[:2, None])
    assert batch_ids.shape == (2, 1, 32)
    source_ids, source_distances = loaded.transform(patches[0], mask[0])
    # The all-invalid patch must be PAD and have zero distance.
    assert source_ids[0] == PAD_ID
    assert source_distances[0] == 0.0
    assert source_ids[2] == PAD_ID


def test_pad_unk_and_valid_code_assignment() -> None:
    values = np.zeros((8, PATCH_NUMERIC_WIDTH), dtype=np.float32)
    mask = np.ones_like(values, dtype=bool)
    cluster0 = values.copy()
    cluster1 = values + 5.0
    training_values = np.concatenate([cluster0, cluster1])
    training_mask = np.concatenate([mask, mask])
    model = fit_codebook(
        training_values.reshape(-1, 1, PATCH_NUMERIC_WIDTH),
        training_mask.reshape(-1, 1, PATCH_NUMERIC_WIDTH),
        k=2,
        seed=42,
        ood_percentile=0.99,
    )
    assert model.ood_threshold == pytest.approx(0.0, abs=1e-5)
    test_values = np.zeros((3, 32, PATCH_NUMERIC_WIDTH), dtype=np.float32)
    test_mask = np.zeros((3, 32, PATCH_NUMERIC_WIDTH), dtype=bool)
    test_values[:, 0, :] = np.stack(
        [cluster0[0], cluster1[0], np.full(PATCH_NUMERIC_WIDTH, 100.0)]
    )
    test_mask[:, 0, :] = True
    ids, distances = model.transform(test_values, test_mask)
    assert ids[0, 0] >= 2 and ids[0, 0] < 4
    assert ids[1, 0] >= 2 and ids[1, 0] < 4
    assert ids[0, 0] != ids[1, 0]
    assert ids[2, 0] == UNK_ID
    assert distances[2, 0] > model.ood_threshold

    empty_ids, empty_distances = model.transform(
        np.zeros((1, 32, PATCH_NUMERIC_WIDTH), dtype=np.float32),
        np.zeros((1, 32, PATCH_NUMERIC_WIDTH), dtype=bool),
    )
    assert empty_ids[0, 0] == PAD_ID
    assert empty_distances[0, 0] == 0.0
    assert np.all(np.isfinite(empty_distances))


def test_fit_codebook_rejects_invalid_data_and_zero_counts() -> None:
    patches, mask = _cluster_patches(include_invalid=False)
    with pytest.raises(ConfigError, match="no valid patches"):
        fit_codebook(patches, np.zeros_like(mask))
    with pytest.raises(ConfigError, match="no valid patches"):
        fit_codebook_vectors(np.zeros((0, 256), dtype=np.float64))
    with pytest.raises(ValueError, match="non-finite"):
        fit_codebook(
            np.full_like(patches, np.nan),
            mask,
        )
    with pytest.raises(ValueError, match="vectors must be"):
        fit_codebook_vectors(np.zeros((4, 255), dtype=np.float64))
    with pytest.raises(ValueError, match="asset_ids and session_ids"):
        fit_codebook(
            patches[:2],
            mask[:2],
            asset_ids=np.asarray(["SYN_A"]),
            session_ids=None,
        )
    with pytest.raises(ValueError, match="invalid codebook k"):
        CodebookModel(
            centroids=np.zeros((0, 256), dtype=np.float64),
            k=0,
            mask_weight=0.25,
            ood_threshold=0.0,
            ood_percentile=0.99,
        )


def test_balanced_sampling_and_future_extremes_do_not_refit_training_only() -> None:
    patches, mask = _cluster_patches(count=6, include_invalid=False)
    asset_ids = np.asarray(["SYN_A", "SYN_B", "SYN_A", "SYN_B", "SYN_A", "SYN_B"])
    session_ids = np.asarray(["s1", "s1", "s2", "s2", "s1", "s1"])
    first = fit_codebook(
        patches,
        mask,
        k=4,
        seed=42,
        max_patches=16,
        asset_ids=asset_ids,
        session_ids=session_ids,
    )
    second = fit_codebook(
        patches,
        mask,
        k=4,
        seed=42,
        max_patches=16,
        asset_ids=asset_ids,
        session_ids=session_ids,
    )
    assert first.fit_hash == second.fit_hash
    before_hash = first.fit_hash
    before_centroids = first.centroids.copy()

    future_values = np.full_like(patches[:1], 1_000_000.0)
    future_ids, future_distances = first.transform(future_values, mask[:1])
    assert np.all(future_ids == UNK_ID)
    assert np.all(future_distances > first.ood_threshold)
    assert first.fit_hash == before_hash
    np.testing.assert_allclose(first.centroids, before_centroids)

    # The pipeline only groups train-role samples for codebook fitting.
    train_time = datetime(2024, 1, 2, 14, 35, tzinfo=UTC)
    samples = [
        {"asset_id": "SYN_A", "t": train_time, "role": "train"},
        {"asset_id": "SYN_A", "t": train_time, "role": "validation"},
        {"asset_id": "SYN_A", "t": train_time, "role": "calibration"},
        {"asset_id": "SYN_A", "t": train_time, "role": "evaluation"},
    ]
    grouped = _group_training_samples(samples)
    assert sum(len(items) for items in grouped.values()) == 1
    assert ("SYN_A", "2024-01-02") in grouped


def _bins_fixture() -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((5, 32, PATCH_NUMERIC_WIDTH), dtype=np.float64)
    mask = np.zeros_like(values, dtype=bool)
    for patch_index, value in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
        values[patch_index, 0, 0] = value
        mask[patch_index, 0, 0] = True
    return values, mask


def test_human_bins_quantiles_ties_missing_and_unseen_future_invariance() -> None:
    values, mask = _bins_fixture()
    bins = fit_human_bins(values, mask, train_hash="train-v1")
    assert isinstance(bins, HumanBins)
    assert bins.thresholds.shape == (16, 5)
    expected = np.quantile(
        np.asarray([1.0, 2.0, 3.0, 4.0, 5.0]),
        [0.1, 0.3, 0.5, 0.7, 0.9],
        method="linear",
    )
    np.testing.assert_allclose(bins.thresholds[0], expected)
    assert np.all(bins.thresholds[1:] == 0.0)
    assert len(bins.fit_hash) == 64
    assert bins.diagnostics["valid_patch_count"] == 5
    assert bins.diagnostics["observed_patch_counts_by_channel"][0] == 5
    assert bins.diagnostics["missing_count"] > 0
    assert len(bins.diagnostics["bin_counts_by_channel"]) == 16

    test_values = np.zeros((2, 32, PATCH_NUMERIC_WIDTH), dtype=np.float64)
    test_mask = np.zeros_like(test_values, dtype=bool)
    test_values[0, 0, 0] = 3.0
    test_mask[0, 0, 0] = True
    test_values[1, 0, 0] = 10.0
    test_mask[1, 0, 0] = True
    encoded = bins.transform(test_values, test_mask)
    assert encoded.shape == (2, 32, 16)
    assert encoded[0, 0, 0] == 3
    assert encoded[1, 0, 0] == 5
    assert np.all(encoded[0, 0, 1:] == -1)
    assert np.all(encoded[0, 1, :] == -1)

    tied_values = np.zeros((3, 32, PATCH_NUMERIC_WIDTH), dtype=np.float64)
    tied_mask = np.zeros_like(tied_values, dtype=bool)
    tied_values[:, 0, 0] = 2.0
    tied_mask[:, 0, 0] = True
    tied = fit_human_bins(tied_values, tied_mask)
    np.testing.assert_allclose(tied.thresholds[0], 2.0)
    tied_bins = tied.transform(test_values[:1], test_mask[:1])
    assert tied_bins[0, 0, 0] == 5
    assert np.all(tied.transform(
        np.zeros((1, 32, PATCH_NUMERIC_WIDTH)), np.zeros((1, 32, PATCH_NUMERIC_WIDTH), dtype=bool)
    ) == -1)

    future_values = np.concatenate([values, np.full_like(values[:1], 1e9)])
    future_mask = np.concatenate([mask, np.ones_like(mask[:1])])
    future_bins = fit_human_bins(future_values, future_mask)
    assert future_bins.fit_hash != bins.fit_hash
    combined = fit_human_bins(
        np.concatenate([values, values[:1] * 0.0]),
        np.concatenate([mask, np.zeros_like(mask[:1])]),
    )
    assert combined.fit_hash == bins.fit_hash

    count_only = np.zeros((1, 32, PATCH_NUMERIC_WIDTH), dtype=np.float64)
    count_mask = np.zeros_like(count_only, dtype=bool)
    count_only[0, 0, 13] = 999.0
    count_mask[0, 0, 13] = True
    ignored = fit_human_bins(count_only, count_mask)
    assert np.all(ignored.thresholds == 0.0)
    assert np.all(ignored.transform(count_only, count_mask) == -1)
