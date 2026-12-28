"""Deterministic surface patch mapping (32 patches x 256 values+masks, doc 04)."""

from __future__ import annotations

import numpy as np

PATCH_COUNT = 32
PATCH_M = 4
PATCH_E = 2
PATCH_NUMERIC_WIDTH = PATCH_M * PATCH_E * 16
PATCH_WIDTH = PATCH_NUMERIC_WIDTH * 2
PAD_ID = 0
UNK_ID = 1
CELL_COUNT_CHANNEL = 13


def patch_index_map(
    *, patch_m: int = PATCH_M, patch_e: int = PATCH_E
) -> list[tuple[int, int, int, int, int, int, int]]:
    """Return ordered mapping (patch, flat_idx, right, m, e, channel, m/e local)."""

    mapping: list[tuple[int, int, int, int, int, int, int]] = []
    patch = 0
    for right in range(2):
        for m_group in range(16 // patch_m):
            for e_group in range(8 // patch_e):
                for m_local in range(patch_m):
                    for e_local in range(patch_e):
                        for channel in range(16):
                            flat = ((m_local * patch_e + e_local) * 16) + channel
                            mapping.append(
                                (
                                    patch,
                                    flat,
                                    right,
                                    m_group * patch_m + m_local,
                                    e_group * patch_e + e_local,
                                    channel,
                                    m_local * patch_e + e_local,
                                )
                            )
                patch += 1
    return mapping


def extract_patches(
    surface: np.ndarray,
    mask: np.ndarray,
    *,
    patch_m: int = PATCH_M,
    patch_e: int = PATCH_E,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract patches from [...,2,16,8,16] surface/mask.

    Output shapes [...,32,128] numeric and [...,32,128] masks. Patch order is
    right then moneyness group then expiry group.
    """

    values = np.asarray(surface)
    mask_arr = np.asarray(mask)
    if values.shape[-4:] != (2, 16, 8, 16) or mask_arr.shape != values.shape:
        raise ValueError("surface/mask must have trailing shape (2,16,8,16)")
    if patch_m <= 0 or patch_e <= 0 or 16 % patch_m != 0 or 8 % patch_e != 0:
        raise ValueError("invalid patch dimensions")
    batch_shape = values.shape[:-4]
    flat = values.reshape(*batch_shape, 2, 16, 8, 16)
    flat_mask = mask_arr.reshape(*batch_shape, 2, 16, 8, 16)
    patches = np.zeros((*batch_shape, PATCH_COUNT, PATCH_NUMERIC_WIDTH), dtype=np.float32)
    patch_masks = np.zeros((*batch_shape, PATCH_COUNT, PATCH_NUMERIC_WIDTH), dtype=bool)
    patch = 0
    for right in range(2):
        for m_group in range(16 // patch_m):
            for e_group in range(8 // patch_e):
                values_block = flat[
                    ...,
                    right,
                    m_group * patch_m : (m_group + 1) * patch_m,
                    e_group * patch_e : (e_group + 1) * patch_e,
                    :,
                ]
                mask_block = flat_mask[
                    ...,
                    right,
                    m_group * patch_m : (m_group + 1) * patch_m,
                    e_group * patch_e : (e_group + 1) * patch_e,
                    :,
                ]
                # reshape from (..., patch_m, patch_e, 16) to (..., patch_m*patch_e*16)
                patches[..., patch, :] = values_block.reshape(
                    *batch_shape, patch_m * patch_e * 16
                )
                patch_masks[..., patch, :] = mask_block.reshape(
                    *batch_shape, patch_m * patch_e * 16
                )
                patch += 1
    return patches, patch_masks


def unpack_patches(
    patches: np.ndarray,
    patch_masks: np.ndarray,
    *,
    patch_m: int = PATCH_M,
    patch_e: int = PATCH_E,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse mapping from [...,32,128] patches/masks to [...,2,16,8,16]."""

    values = np.asarray(patches)
    mask_arr = np.asarray(patch_masks)
    if values.shape[-2:] != (PATCH_COUNT, PATCH_NUMERIC_WIDTH) or mask_arr.shape != values.shape:
        raise ValueError("invalid patch shapes")
    batch_shape = values.shape[:-2]
    surface = np.zeros((*batch_shape, 2, 16, 8, 16), dtype=np.float32)
    mask = np.zeros((*batch_shape, 2, 16, 8, 16), dtype=bool)
    patch = 0
    for right in range(2):
        for m_group in range(16 // patch_m):
            for e_group in range(8 // patch_e):
                values_block = values[..., patch, :].reshape(
                    *batch_shape, patch_m, patch_e, 16
                )
                mask_block = mask_arr[..., patch, :].reshape(
                    *batch_shape, patch_m, patch_e, 16
                )
                surface[
                    ...,
                    right,
                    m_group * patch_m : (m_group + 1) * patch_m,
                    e_group * patch_e : (e_group + 1) * patch_e,
                    :,
                ] = values_block
                mask[
                    ...,
                    right,
                    m_group * patch_m : (m_group + 1) * patch_m,
                    e_group * patch_e : (e_group + 1) * patch_e,
                    :,
                ] = mask_block
                patch += 1
    return surface, mask


def pack_patch_vectors(
    patch_values: np.ndarray, patch_mask: np.ndarray
) -> np.ndarray:
    """Concatenate numeric width 128 + boolean mask width 128 => 256."""

    values = np.asarray(patch_values, dtype=np.float32)
    mask = np.asarray(patch_mask, dtype=bool)
    if values.shape[-1] != PATCH_NUMERIC_WIDTH or mask.shape != values.shape:
        raise ValueError("invalid patch vector shapes")
    return np.concatenate([values, mask.astype(np.float32)], axis=-1)


def patch_is_valid(patch_mask: np.ndarray) -> np.ndarray:
    """A patch is valid when any economics channel (excluding cell-count ch13) is valid."""

    mask = np.asarray(patch_mask, dtype=bool)
    if mask.shape[-1] != PATCH_NUMERIC_WIDTH:
        raise ValueError("invalid patch mask width")
    channel_indices = np.arange(PATCH_NUMERIC_WIDTH) % 16
    economics = channel_indices != CELL_COUNT_CHANNEL
    return np.any(mask[..., economics], axis=-1)


__all__ = [
    "CELL_COUNT_CHANNEL",
    "PAD_ID",
    "PATCH_COUNT",
    "PATCH_E",
    "PATCH_M",
    "PATCH_NUMERIC_WIDTH",
    "PATCH_WIDTH",
    "UNK_ID",
    "extract_patches",
    "pack_patch_vectors",
    "patch_index_map",
    "patch_is_valid",
    "unpack_patches",
]
