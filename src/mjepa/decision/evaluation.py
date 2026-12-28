"""Top-K recall/utility evaluation helper for decision providers (M11)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def top_k_recall(
    ranked_ids: Sequence[str],
    viable_ids: set[str],
    *,
    k: int,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be positive")
    top = list(ranked_ids[:k])
    hits = [item for item in top if item in viable_ids]
    return {
        "k": int(k),
        "returned": len(top),
        "hits": len(hits),
        "recall": float(len(hits) / len(viable_ids)) if viable_ids else 0.0,
        "top_k": top,
    }


def compare_top_k(
    local_ranked: Sequence[str],
    provider_ranked: Sequence[str],
    viable_ids: set[str],
    *,
    k: int,
) -> dict[str, Any]:
    local_recall = top_k_recall(local_ranked, viable_ids, k=k)
    provider_recall = top_k_recall(provider_ranked, viable_ids, k=k)
    return {
        "local": local_recall,
        "provider": provider_recall,
        "recall_delta": provider_recall["recall"] - local_recall["recall"],
        "same_budget": len(local_ranked[:k]) == len(provider_ranked[:k]),
        "scientific_pass": False,
    }


__all__ = ["compare_top_k", "top_k_recall"]
