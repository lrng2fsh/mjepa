from __future__ import annotations

import numpy as np
import pytest

from mjepa.tokenizers.numeric import ContinuousTokenizer, TokenBatch
from mjepa.tokenizers.patches import (
    CELL_COUNT_CHANNEL,
    PATCH_COUNT,
    PATCH_NUMERIC_WIDTH,
    PATCH_WIDTH,
    extract_patches,
    pack_patch_vectors,
    patch_index_map,
    patch_is_valid,
    unpack_patches,
)


def _sentinel_surface() -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((2, 16, 8, 16), dtype=np.float32)
    mask = np.zeros((2, 16, 8, 16), dtype=bool)
    for right in range(2):
        for moneyness in range(16):
            for expiry in range(8):
                for channel in range(16):
                    value = (
                        right * 10000.0
                        + moneyness * 100.0
                        + expiry * 10.0
                        + channel
                    )
                    values[right, moneyness, expiry, channel] = value
                    mask[right, moneyness, expiry, channel] = (
                        (right + moneyness + expiry + channel) % 3 == 0
                    )
    return values, mask


def test_patch_index_map_geometry_and_inverse_sentinel_grid() -> None:
    surface, mask = _sentinel_surface()
    patches, patch_masks = extract_patches(surface, mask)
    assert patches.shape == (PATCH_COUNT, PATCH_NUMERIC_WIDTH)
    assert patch_masks.shape == (PATCH_COUNT, PATCH_NUMERIC_WIDTH)

    mapping = patch_index_map()
    assert len(mapping) == PATCH_COUNT * PATCH_NUMERIC_WIDTH
    assert sorted({entry[0] for entry in mapping}) == list(range(PATCH_COUNT))
    for patch, flat, right, moneyness, expiry, channel, local in mapping:
        assert patches[patch, flat] == pytest.approx(
            surface[right, moneyness, expiry, channel]
        )
        assert patch_masks[patch, flat] == mask[right, moneyness, expiry, channel]
        assert local == ((moneyness % 4) * 2 + (expiry % 2))

    # Patch order is right, then moneyness group (4), then expiry group (4).
    assert patches[0, 0] == pytest.approx(surface[0, 0, 0, 0])
    assert patches[1, 0] == pytest.approx(surface[0, 0, 2, 0])
    assert patches[4, 0] == pytest.approx(surface[0, 4, 0, 0])
    assert patches[16, 0] == pytest.approx(surface[1, 0, 0, 0])
    assert patches[31, -1] == pytest.approx(surface[1, 15, 7, 15])

    restored, restored_mask = unpack_patches(patches, patch_masks)
    np.testing.assert_allclose(restored, surface)
    np.testing.assert_array_equal(restored_mask, mask)

    batch_patches, batch_masks = extract_patches(
        np.stack([surface, surface]), np.stack([mask, mask])
    )
    assert batch_patches.shape == (2, PATCH_COUNT, PATCH_NUMERIC_WIDTH)
    np.testing.assert_allclose(batch_patches[1], patches)
    np.testing.assert_array_equal(batch_masks[1], patch_masks)
    restored_batch, restored_batch_mask = unpack_patches(batch_patches, batch_masks)
    np.testing.assert_allclose(restored_batch[0], surface)
    np.testing.assert_array_equal(restored_batch_mask[1], mask)


def test_patch_vectors_pad_validity_and_validation_errors() -> None:
    surface, mask = _sentinel_surface()
    patches, patch_masks = extract_patches(surface, mask)
    packed = pack_patch_vectors(patches, patch_masks)
    assert packed.shape == (PATCH_COUNT, PATCH_WIDTH)
    assert packed.dtype == np.float32
    np.testing.assert_allclose(packed[:, :PATCH_NUMERIC_WIDTH], patches)
    np.testing.assert_allclose(
        packed[:, PATCH_NUMERIC_WIDTH:],
        patch_masks.astype(np.float32),
    )
    assert np.all(np.isfinite(packed))

    only_count = np.zeros((2, PATCH_COUNT, PATCH_NUMERIC_WIDTH), dtype=bool)
    only_count[0, 0, CELL_COUNT_CHANNEL] = True
    only_count[1, 0, 0] = True
    valid = patch_is_valid(only_count)
    assert valid[0, 0] == np.bool_(False)
    assert valid[1, 0] == np.bool_(True)
    assert not np.any(patch_is_valid(np.zeros((32, 128), dtype=bool)))

    no_values = np.zeros((2, 16, 8, 16), dtype=np.float32)
    no_mask = np.zeros((2, 16, 8, 16), dtype=bool)
    clean_patches, clean_masks = extract_patches(no_values, no_mask)
    assert np.all(clean_patches == 0.0)
    assert np.all(np.isfinite(clean_patches))
    assert not np.any(patch_is_valid(clean_masks))

    with pytest.raises(ValueError, match="trailing shape"):
        extract_patches(np.zeros((2, 16, 8, 15)), np.zeros((2, 16, 8, 15), dtype=bool))
    with pytest.raises(ValueError, match="patch dimensions"):
        extract_patches(surface, mask, patch_m=3)
    with pytest.raises(ValueError, match="patch shapes"):
        unpack_patches(np.zeros((31, 128)), np.zeros((31, 128), dtype=bool))
    with pytest.raises(ValueError, match="patch vector shapes"):
        pack_patch_vectors(np.zeros((32, 127)), np.zeros((32, 127), dtype=bool))


def test_continuous_tokenizer_masks_invalid_values_and_patch_ids() -> None:
    surface = np.zeros((2, 3, 2, 16, 8, 16), dtype=np.float32)
    surface_mask = np.zeros_like(surface, dtype=bool)
    surface[0, 0, 0, 0, 0, 0] = 1.25
    surface_mask[0, 0, 0, 0, 0, 0] = True
    surface[0, 1, 1, 15, 7, 15] = np.nan
    surface_mask[0, 1, 1, 15, 7, 15] = False
    context = np.zeros((2, 3, 12), dtype=np.float32)
    context_mask = np.zeros_like(context, dtype=bool)
    context[1, 2, 4] = 2.5
    context_mask[1, 2, 4] = True
    context[0, 0, 0] = np.inf
    context_mask[0, 0, 0] = False

    tokenizer = ContinuousTokenizer(
        feature_version="surface-v1", train_hash="train-hash-v1"
    )
    tokenizer.fit(None, train_manifest={"feature_sha256": "manifest-hash"}, seed=42)
    batch = tokenizer.transform(
        {
            "surface": surface,
            "surface_mask": surface_mask,
            "context": context,
            "context_mask": context_mask,
            "asset_id": np.asarray([1, 2], dtype=np.int64),
            "decision_ts": np.asarray([[10, 20, 30], [10, 20, 30]], dtype=np.int64),
        }
    )
    assert isinstance(batch, TokenBatch)
    assert batch.version == "continuous-v1"
    assert batch.train_hash == "manifest-hash"
    assert batch.feature_version == "surface-v1"
    assert batch.values.dtype == np.float32
    assert batch.values.shape == surface.shape
    assert batch.context.shape == (2, 3, 12)
    assert np.all(np.isfinite(batch.values))
    assert np.all(np.isfinite(batch.context))
    assert np.all(batch.values[~batch.mask] == 0.0)
    assert np.all(batch.context[~batch.context_mask] == 0.0)
    assert batch.values[0, 0, 0, 0, 0, 0] == pytest.approx(1.25)
    assert batch.context[1, 2, 4] == pytest.approx(2.5)

    class _FakeCodebook:
        def transform(self, patch_values: np.ndarray, patch_mask: np.ndarray):
            assert patch_values.shape == (2, 3, 32, 128)
            assert patch_mask.shape == patch_values.shape
            return np.full((2, 3, 32), 2, dtype=np.int64), np.zeros((2, 3, 32))

    tokenizer.populate_patch_ids(batch, _FakeCodebook())
    assert batch.patch_ids is not None
    assert batch.patch_ids.shape == (2, 3, 32)
    assert batch.patch_ids.dtype == np.int64
    batch.validate()

    bad = TokenBatch(
        values=batch.values,
        mask=batch.mask,
        context=batch.context,
        context_mask=batch.context_mask,
        asset_id=batch.asset_id,
        decision_ts=batch.decision_ts,
        version="v",
        train_hash="h",
        feature_version="f",
        patch_ids=np.zeros((2, 3, 31), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="patch_ids"):
        bad.validate()
    with pytest.raises(ValueError, match="mapping"):
        tokenizer.transform({})  # type: ignore[arg-type]
