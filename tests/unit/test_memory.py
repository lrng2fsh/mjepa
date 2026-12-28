from __future__ import annotations

import numpy as np
import pytest

from mjepa.exceptions import ConfigError
from mjepa.memory import (
    build_transition_matrix,
    historical_neighbor_query,
    transition_predict,
)
from mjepa.profiles import EMBEDDING_DIM


def _record(
    asset: str,
    decision_us: int,
    label_end_us: int,
    label_available_us: int,
    embedding: np.ndarray,
    *,
    y: float = 1.0,
    state_id: int = 0,
    session: str = "2024-01-02",
) -> dict:
    return {
        "asset_id": asset,
        "decision_us": decision_us,
        "session_date": session,
        "state_id": state_id,
        "embedding": embedding,
        "Y_H": y,
        "R_H": 0.01,
        "label_end_us": label_end_us,
        "label_available_us": label_available_us,
    }


def test_transition_matrix_laplace_hand_counts_and_validation() -> None:
    result = build_transition_matrix([[0, 1], [0, 1]], k=2, alpha=1.0)
    # Row 0: counts [0,2] + alpha => [1,3] / 4. Row 1: [0,0]+1 => [.5,.5].
    assert result["counts"] == [[0, 2], [0, 0]]
    assert result["probabilities"] == [[0.25, 0.75], [0.5, 0.5]]
    assert result["occupancy"] == pytest.approx([0.5, 0.5])
    assert result["total_transitions"] == 2
    predict = transition_predict(np.asarray(result["probabilities"]), 0)
    assert predict["0"] == pytest.approx(0.25)
    assert predict["1"] == pytest.approx(0.75)
    with pytest.raises(ConfigError, match="state id"):
        build_transition_matrix([[0, 2]], k=2)
    with pytest.raises(ConfigError, match="positive"):
        build_transition_matrix([[0]], k=0)
    with pytest.raises(ConfigError, match="state id"):
        transition_predict(np.asarray(result["probabilities"]), 2)


def test_historical_neighbor_query_as_of_self_overlap_and_future_exclusion() -> None:
    query = np.zeros(EMBEDDING_DIM)
    query[0] = 1.0
    future_best = np.zeros(EMBEDDING_DIM)
    future_best[0] = 1.0
    same_day = np.zeros(EMBEDDING_DIM)
    same_day[0] = 0.99
    earlier = np.zeros(EMBEDDING_DIM)
    earlier[0] = 0.8
    earlier[1] = 0.2
    other = np.zeros(EMBEDDING_DIM)
    other[1] = 1.0
    records = [
        # Highest similarity but outcome not yet available at as_of.
        _record(
            "SYN_B",
            1,
            20,
            500,
            future_best,
            y=99.0,
            session="2024-01-03",
        ),
        # Highest available but same asset/day overlap.
        _record(
            "SYN_A",
            10,
            20,
            30,
            same_day,
            y=2.0,
            session="2024-01-02",
        ),
        # Eligible earlier neighbor.
        _record(
            "SYN_C",
            10,
            20,
            30,
            earlier,
            y=3.0,
            state_id=1,
            session="2024-01-02",
        ),
        # Eligible orthogonal neighbor.
        _record(
            "SYN_B",
            11,
            21,
            31,
            other,
            y=4.0,
            session="2024-01-02",
        ),
        # Self record must be excluded.
        _record(
            "SYN_A",
            50,
            60,
            60,
            query,
            y=100.0,
            session="2024-01-02",
        ),
    ]
    as_of_us = 100
    result = historical_neighbor_query(
        records,
        query,
        query_asset_id="SYN_A",
        query_decision_us=as_of_us,
        query_session_date="2024-01-02",
        as_of_us=as_of_us,
        k=20,
    )
    assert result["status"] == "ok"
    assert result["cohort_count"] == 2
    assert [item["asset_id"] for item in result["neighbors"]] == ["SYN_C", "SYN_B"]
    assert result["neighbors"][0]["similarity"] > result["neighbors"][1]["similarity"]
    assert all(item["observed_Y_H"] <= 4.0 for item in result["neighbors"])
    assert result["neighbors"][0]["observed_Y_H"] == 3.0

    # Future top-similarity record excluded; unknown asset gives explicit unavailable.
    empty = historical_neighbor_query(
        [records[0]],
        query,
        query_asset_id="SYN_A",
        query_decision_us=as_of_us,
        query_session_date="2024-01-02",
        as_of_us=as_of_us,
    )
    assert empty["status"] == "unavailable"
    assert empty["reason"] == "no_eligible_matured_neighbors"
    assert empty["neighbors"] == []

    with pytest.raises(ConfigError, match="query embedding"):
        historical_neighbor_query(
            records,
            np.zeros(EMBEDDING_DIM - 1),
            query_asset_id="SYN_A",
            query_decision_us=as_of_us,
            query_session_date="2024-01-02",
            as_of_us=as_of_us,
        )
    with pytest.raises(ConfigError, match="k must be positive"):
        historical_neighbor_query(
            records,
            query,
            query_asset_id="SYN_A",
            query_decision_us=as_of_us,
            query_session_date="2024-01-02",
            as_of_us=as_of_us,
            k=0,
        )


def test_identical_zero_embedding_query_is_deterministic_no_nan() -> None:
    zero = np.zeros(EMBEDDING_DIM)
    records = [
        _record(
            "SYN_A",
            10,
            20,
            30,
            zero,
            y=1.0,
            session="2024-01-03",
        ),
        _record(
            "SYN_B",
            11,
            21,
            31,
            zero,
            y=2.0,
            session="2024-01-03",
        ),
    ]
    first = historical_neighbor_query(
        records,
        zero,
        query_asset_id="SYN_C",
        query_decision_us=100,
        query_session_date="2024-01-04",
        as_of_us=100,
    )
    second = historical_neighbor_query(
        records,
        zero,
        query_asset_id="SYN_C",
        query_decision_us=100,
        query_session_date="2024-01-04",
        as_of_us=100,
    )
    assert first == second
    assert all(item["similarity"] == 0.0 for item in first["neighbors"])
    assert all(
        np.isfinite(item["similarity"]) for item in first["neighbors"]
    )
