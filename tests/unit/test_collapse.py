from __future__ import annotations

import numpy as np
import pytest

from mjepa.models.collapse import collapse_detector, embedding_diagnostics


def test_healthy_random_embeddings_not_collapsed() -> None:
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(512, 128))
    report = embedding_diagnostics(embeddings)
    assert report["valid"] is True
    assert report["collapsed"] is False
    assert report["reasons"] == []
    assert report["median_feature_std"] > 0.05
    assert report["effective_rank"] > 8.0
    assert abs(report["mean_pairwise_cosine"]) < 0.98
    assert len(report["eigenvalues"]) == 128


def test_forced_constant_embedding_triggers_all_collapse_reasons() -> None:
    embeddings = np.ones((32, 128), dtype=np.float64) * 3.0
    report = collapse_detector(embeddings)
    assert report["collapsed"] is True
    assert "median_feature_std_below_0.05" in report["reasons"]
    assert "effective_rank_below_8" in report["reasons"]
    assert "mean_pairwise_cosine_above_0.98" in report["reasons"]
    assert report["effective_rank"] == pytest.approx(0.0, abs=1e-9)
    assert report["trace"] == pytest.approx(0.0, abs=1e-12)


def test_low_rank_and_pathological_outputs_trigger_collapse() -> None:
    rng = np.random.default_rng(7)
    coefficients = rng.normal(size=(64, 2))
    embeddings = np.concatenate(
        [coefficients, np.zeros((64, 126))], axis=1
    )
    report = collapse_detector(embeddings)
    assert report["collapsed"] is True
    assert report["effective_rank"] < 8.0
    assert "effective_rank_below_8" in report["reasons"]

    nonfinite = np.ones((8, 128), dtype=np.float64)
    nonfinite[0, 0] = np.nan
    bad = collapse_detector(nonfinite)
    assert bad["collapsed"] is True
    assert "nonfinite_embeddings" in bad["reasons"]

    tiny = collapse_detector(np.ones((1, 128), dtype=np.float64))
    assert tiny["collapsed"] is True
    assert "insufficient_samples" in tiny["reasons"]

    with pytest.raises(ValueError, match="2D"):
        embedding_diagnostics(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="dimension"):
        embedding_diagnostics(np.zeros((4, 0)))


def test_effective_rank_hand_example_and_zero_trace() -> None:
    # Two orthogonal directions explain variance equally: p=[0.5,0.5] => rank 2.
    embeddings = np.asarray(
        [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=np.float64
    )
    report = embedding_diagnostics(embeddings)
    assert report["effective_rank"] == pytest.approx(2.0)
    assert report["trace"] == pytest.approx(4.0 / 3.0)
    assert report["mean_pairwise_cosine"] == pytest.approx(-1.0 / 3.0, abs=1e-12)
    zero = embedding_diagnostics(np.zeros((4, 2), dtype=np.float64))
    assert zero["effective_rank"] == 0.0
    assert zero["collapsed"] is True
