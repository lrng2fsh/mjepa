"""Embedding collapse diagnostics and engineering stop detector (doc 05)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _to_numpy(embeddings: Any) -> np.ndarray:
    if hasattr(embeddings, "detach"):
        value = embeddings.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value, dtype=np.float64)
    return np.asarray(embeddings, dtype=np.float64)


def embedding_diagnostics(
    embeddings: Any,
) -> dict[str, Any]:
    """Compute std, covariance spectrum, effective rank and cosine statistics."""

    z = _to_numpy(embeddings)
    if z.ndim != 2:
        raise ValueError("embeddings must be 2D [N, D]")
    n, d = z.shape
    if d < 1:
        raise ValueError("embedding dimension must be positive")
    finite = bool(np.all(np.isfinite(z)))
    if n < 2:
        return {
            "n": int(n),
            "d": int(d),
            "valid": False,
            "collapsed": True,
            "reasons": ["insufficient_samples"],
            "finite": finite,
            "feature_stds": [],
            "median_feature_std": None,
            "eigenvalues": [],
            "effective_rank": 0.0,
            "mean_pairwise_cosine": None,
            "mean_cosine": None,
            "trace": 0.0,
        }
    if not finite:
        return {
            "n": int(n),
            "d": int(d),
            "valid": False,
            "collapsed": True,
            "reasons": ["nonfinite_embeddings"],
            "finite": False,
            "feature_stds": [],
            "median_feature_std": None,
            "eigenvalues": [],
            "effective_rank": 0.0,
            "mean_pairwise_cosine": None,
            "mean_cosine": None,
            "trace": None,
        }
    feature_stds = np.std(z, axis=0, ddof=1)
    median_std = float(np.median(feature_stds))
    centered = z - np.mean(z, axis=0, keepdims=True)
    covariance = (centered.T @ centered) / float(n - 1)
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    trace = float(np.sum(eigenvalues))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    if trace <= 0.0 or not np.isfinite(trace):
        effective_rank = 0.0
    else:
        probabilities = eigenvalues / trace
        positive = probabilities[probabilities > 0.0]
        entropy = float(-np.sum(positive * np.log(positive)))
        effective_rank = float(np.exp(entropy))
    norms = np.linalg.norm(z, axis=1)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    normalized = z / safe_norms[:, None]
    gram = normalized @ normalized.T
    pair_mask = ~np.eye(n, dtype=bool)
    if np.any(pair_mask):
        # Zero vectors have cosine 0 with every other vector.
        nonzero_pair = pair_mask & (norms[:, None] > 0.0) & (norms[None, :] > 0.0)
        mean_cosine = (
            float(np.mean(gram[nonzero_pair])) if np.any(nonzero_pair) else 0.0
        )
    else:
        mean_cosine = 0.0
    reasons: list[str] = []
    if median_std < 0.05:
        reasons.append("median_feature_std_below_0.05")
    if effective_rank < 8.0:
        reasons.append("effective_rank_below_8")
    if mean_cosine > 0.98:
        reasons.append("mean_pairwise_cosine_above_0.98")
    return {
        "n": int(n),
        "d": int(d),
        "valid": True,
        "collapsed": bool(reasons),
        "reasons": reasons,
        "finite": True,
        "feature_stds": [float(value) for value in feature_stds],
        "median_feature_std": median_std,
        "eigenvalues": [float(value) for value in eigenvalues],
        "effective_rank": effective_rank,
        "mean_pairwise_cosine": mean_cosine,
        "mean_cosine": mean_cosine,
        "trace": trace,
        "thresholds": {
            "median_feature_std_min": 0.05,
            "effective_rank_min": 8.0,
            "mean_pairwise_cosine_max": 0.98,
            "min_samples": 2,
        },
    }


def collapse_detector(
    embeddings: Any,
    *,
    min_samples: int = 2,
) -> dict[str, Any]:
    diagnostics = embedding_diagnostics(embeddings)
    if diagnostics["n"] < min_samples:
        diagnostics["collapsed"] = True
        reasons = list(diagnostics.get("reasons", []))
        if "insufficient_samples" not in reasons:
            reasons.append("insufficient_samples")
        diagnostics["reasons"] = reasons
    return diagnostics


__all__ = ["collapse_detector", "embedding_diagnostics"]
