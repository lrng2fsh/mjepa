"""Patch extraction, human bins and deterministic train-only patch codebooks (M05)."""

from .bins import DEFAULT_BIN_QUANTILES, HumanBins, fit_human_bins
from .codebook import (
    CODEBOOK_VERSION,
    CodebookModel,
    fit_codebook,
    fit_codebook_vectors,
    load_codebook,
    patch_vectors,
    save_codebook,
)
from .numeric import ContinuousTokenizer, TokenBatch, Tokenizer
from .patches import (
    CELL_COUNT_CHANNEL,
    PAD_ID,
    PATCH_COUNT,
    PATCH_E,
    PATCH_M,
    PATCH_NUMERIC_WIDTH,
    PATCH_WIDTH,
    UNK_ID,
    extract_patches,
    pack_patch_vectors,
    patch_index_map,
    patch_is_valid,
    unpack_patches,
)
from .pipeline import tokenize_audit, tokenize_fit, tokenizer_dir

__all__ = [
    "CELL_COUNT_CHANNEL",
    "CODEBOOK_VERSION",
    "DEFAULT_BIN_QUANTILES",
    "PAD_ID",
    "PATCH_COUNT",
    "PATCH_E",
    "PATCH_M",
    "PATCH_NUMERIC_WIDTH",
    "PATCH_WIDTH",
    "UNK_ID",
    "CodebookModel",
    "ContinuousTokenizer",
    "HumanBins",
    "TokenBatch",
    "Tokenizer",
    "extract_patches",
    "fit_codebook",
    "fit_codebook_vectors",
    "fit_human_bins",
    "load_codebook",
    "pack_patch_vectors",
    "patch_index_map",
    "patch_is_valid",
    "patch_vectors",
    "save_codebook",
    "tokenize_audit",
    "tokenize_fit",
    "tokenizer_dir",
    "unpack_patches",
]
