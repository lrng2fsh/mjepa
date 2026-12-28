from __future__ import annotations

import numpy as np
import pytest

from mjepa.exceptions import ConfigError
from mjepa.world.scenario import energy_score, generate_synthetic_paths


def _residuals(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    residuals = rng.normal(0.0, 0.001, size=(200, 12, 3))
    residuals[:, :, 0] *= 1.0
    residuals[:, :, 1] *= 0.5
    residuals[:, :, 2] *= 0.5
    return residuals


def test_energy_score_hand_identity_and_validation() -> None:
    samples = np.asarray([[0.0], [2.0], [4.0]])
    observation = np.asarray([1.0])
    # E|X-y| = (1+1+3)/3 = 5/3; half E|X-X'| = .5*(mean ordered diff=4/3?)
    # ordered diffs: [[0,2,4],[2,0,2],[4,2,0]] mean=16/9; half=8/9.
    expected = 5.0 / 3.0 - 0.5 * (16.0 / 9.0)
    assert energy_score(samples, observation) == pytest.approx(expected)
    identical = energy_score(np.ones((4, 2)), np.asarray([1.0, 1.0]))
    assert identical == pytest.approx(0.0)
    with pytest.raises(ConfigError, match="shapes"):
        energy_score(np.zeros((2, 3)), np.zeros(2))
    with pytest.raises(ConfigError, match="non-finite"):
        energy_score(np.asarray([[float("nan")]]), np.asarray([0.0]))
    with pytest.raises(ConfigError, match="invalid"):
        energy_score(np.zeros((0, 2)), np.zeros(2))


def test_seeded_paths_positivity_tte_clipping_and_immutability() -> None:
    residuals = _residuals()
    first = generate_synthetic_paths(
        residuals,
        base_spot=100.0,
        base_iv=0.2,
        base_spread=0.05,
        base_tte_years=0.05,
        paths=256,
        seed=42,
    )
    second = generate_synthetic_paths(
        residuals,
        base_spot=100.0,
        base_iv=0.2,
        base_spread=0.05,
        base_tte_years=0.05,
        paths=256,
        seed=42,
    )
    assert first["path_hash"] == second["path_hash"]
    arrays = first["arrays"]
    assert arrays["spot"].shape == (256, 12)
    assert np.all(arrays["spot"] > 0.0)
    assert np.all(arrays["iv"] >= 0.01)
    assert np.all(arrays["iv"] <= 3.0)
    assert np.all(arrays["spread"] > 0.0)
    assert np.all(arrays["tte_years"] > 0.0)
    assert np.all(np.diff(arrays["tte_years"], axis=1) <= 0.0)
    assert 0.0 <= first["clipped_fraction"] <= 1.0
    assert 0.0 <= first["rejected_fraction"] <= 1.0
    assert first["simulated"] is True
    assert first["valid_path_count"] <= 256
    different = generate_synthetic_paths(
        residuals,
        base_spot=100.0,
        base_iv=0.2,
        base_spread=0.05,
        base_tte_years=0.05,
        paths=256,
        seed=43,
    )
    assert different["path_hash"] != first["path_hash"]

    # Paths with very short TTE are rejected rather than producing negative TTE.
    inverted = generate_synthetic_paths(
        residuals,
        base_spot=100.0,
        base_iv=0.2,
        base_spread=0.05,
        base_tte_years=0.0001,
        paths=32,
        seed=42,
    )
    assert inverted["rejected_fraction"] == 1.0
    assert inverted["valid_path_count"] == 0
    assert inverted["usable"] is False
    with pytest.raises(ConfigError, match="residuals"):
        generate_synthetic_paths(
            np.zeros((2, 11, 3)),
            base_spot=100.0,
            base_iv=0.2,
            base_spread=0.05,
            base_tte_years=0.05,
        )
    with pytest.raises(ConfigError, match="invalid scenario"):
        generate_synthetic_paths(
            residuals,
            base_spot=0.0,
            base_iv=0.2,
            base_spread=0.05,
            base_tte_years=0.05,
        )
    with pytest.raises(ConfigError, match="empty residual"):
        generate_synthetic_paths(
            np.zeros((0, 12, 3)),
            base_spot=100.0,
            base_iv=0.2,
            base_spread=0.05,
            base_tte_years=0.05,
        )
