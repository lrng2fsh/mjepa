from __future__ import annotations

from mjepa.models.controls import (
    run_synthetic_probe_control,
    synthetic_probability_control,
)


def test_synthetic_predictable_probe_beats_naive_and_null_is_not_robust() -> None:
    first = run_synthetic_probe_control(seed=42)
    second = run_synthetic_probe_control(seed=42)
    assert first["synthetic_only"] is True
    assert first["scientific_pass"] is False
    assert first["positive_control_passed"] is True
    assert first["null_no_robust_alpha"] is True
    assert first["predictable"]["all_finite"] is True
    assert first["null"]["all_finite"] is True
    assert first["predictable"]["relative_improvement"] > 0.02
    assert first["null"]["relative_improvement"] <= 0.02
    assert first["predictable"]["head_eval_pinball"] < first["predictable"][
        "naive_eval_pinball"
    ]
    assert first["predictable"] == second["predictable"]
    assert first["null"] == second["null"]
    assert first["n_train"] == 2048 and first["n_eval"] == 1024
    assert first["status"] == "ok"


def test_synthetic_no_signal_control_explicitly_non_scientific() -> None:
    report = synthetic_probability_control(seed=42)
    assert report["synthetic_only"] is True
    assert report["scientific_pass"] is False
    assert report["no_robust_alpha"] is True
    assert report["null_pinball"] > 0.0
    assert report["n_eval"] == 512
