from __future__ import annotations

from pathlib import Path

import pytest

from mjepa.config import load_config
from mjepa.exceptions import GateError, RightsError
from mjepa.shadow import (
    monitor_events,
    require_shadow_start_authorization,
    run_shadow_replay,
    shadow_status,
    stop_shadow_process,
)
from tests.conftest import REPO_ROOT


def test_shadow_mock_replay_idempotent_truthful_and_starts_stopped(
    tmp_path: Path,
) -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    state_dir = tmp_path / "shadow"
    initial = shadow_status(config, state_dir=state_dir)
    assert initial["process_state"] == "STOPPED"
    assert initial["orders_enabled"] is False
    assert initial["live_service_enabled"] is False

    first = run_shadow_replay(
        config, synthetic=True, state_dir=state_dir, min_sessions=30
    )
    assert first["synthetic"] is True
    assert first["scientific_pass"] is False
    assert first["g4_attempted"] is False
    assert first["process_state"] == "STOPPED"
    assert first["orders_enabled"] is False
    assert first["forecast_count"] > 0
    assert first["score_count"] > 0
    assert first["sessions"] == 19
    assert first["new_forecasts"] == first["forecast_count"]
    assert first["new_scores"] == first["score_count"]
    assert "insufficient_shadow_sessions" in first["monitoring"]["warnings"]
    assert first["monitoring"]["paper_requirement_met"] is False
    assert first["status"] == "INSUFFICIENT_SESSIONS_OR_WARNINGS"
    assert first["forecast_count"] >= first["score_count"]

    second = run_shadow_replay(
        config, synthetic=True, state_dir=state_dir, min_sessions=30
    )
    assert second["new_forecasts"] == 0
    assert second["new_scores"] == 0
    assert second["forecast_count"] == first["forecast_count"]
    assert second["score_count"] == first["score_count"]
    assert second["monitoring"]["warnings"] == first["monitoring"]["warnings"]
    status = shadow_status(config, state_dir=state_dir)
    assert status["process_state"] == "STOPPED"
    assert status["orders_enabled"] is False
    assert status["forecast_count"] == first["forecast_count"]
    assert status["score_count"] == first["score_count"]
    assert Path(status["state_path"]).is_file()

    with pytest.raises(RightsError, match="real shadow"):
        run_shadow_replay(config, synthetic=False, state_dir=state_dir)


def test_shadow_monitoring_stop_conditions_and_no_auto_start() -> None:
    healthy = monitor_events(
        sessions_completed=30,
        coverage=0.8,
        ood_fraction=0.01,
        abstain_fraction=0.0,
        rights_ok=True,
        data_gaps=0,
        stale_snapshots=0,
        model_version_ok=True,
    )
    assert healthy["action"] == "OK"
    assert healthy["paper_requirement_met"] is True
    assert monitor_events(
        sessions_completed=30, coverage=0.8, rights_ok=False
    )["stops"] == ["rights_cancelled"]
    stale = monitor_events(
        sessions_completed=30, coverage=0.8, stale_snapshots=1
    )
    assert stale["action"] == "STOP"
    assert "stale_snapshot" in stale["stops"]
    rollback = monitor_events(
        sessions_completed=30, coverage=0.8, model_version_ok=False
    )
    assert "model_version_mismatch_or_rollback" in rollback["stops"]
    gaps = monitor_events(sessions_completed=30, coverage=0.8, data_gaps=1)
    assert gaps["action"] == "WARN"
    assert "data_gaps_observed" in gaps["warnings"]
    sustained = monitor_events(sessions_completed=30, coverage=0.8, data_gaps=3)
    assert "sustained_data_gap" in sustained["stops"]
    drift = monitor_events(
        sessions_completed=30, coverage=0.8, ood_fraction=0.2, abstain_fraction=0.2
    )
    assert drift["warnings"] == [
        "ood_fraction_above_0.10",
        "abstain_fraction_above_0.10",
    ]
    cover = monitor_events(sessions_completed=20, coverage=0.5)
    assert "coverage_outside_0.70_0.90" in cover["warnings"]
    short = monitor_events(sessions_completed=19, coverage=0.8)
    assert short["action"] == "WARN"
    assert "insufficient_shadow_sessions" in short["warnings"]

    config = load_config(REPO_ROOT / "configs" / "v1.json")
    with pytest.raises(GateError, match="operator start"):
        require_shadow_start_authorization(config, explicit_operator_start=False)
    with pytest.raises(RightsError, match="rights"):
        require_shadow_start_authorization(config, explicit_operator_start=True)
    fake_config = {"limits": {"allow_real_data": True}}
    with pytest.raises(GateError, match="not implemented"):
        require_shadow_start_authorization(
            fake_config,  # type: ignore[arg-type]
            explicit_operator_start=True,
        )


def test_shadow_stop_and_rollback_warning(tmp_path: Path) -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    state_dir = tmp_path / "shadow"
    run_shadow_replay(config, synthetic=True, state_dir=state_dir)
    stopped = stop_shadow_process(
        config, reason="model_rollback_detected", state_dir=state_dir
    )
    assert stopped["process_state"] == "STOPPED"
    status = shadow_status(config, state_dir=state_dir)
    assert status["process_state"] == "STOPPED"
    assert status["orders_enabled"] is False
    assert "model_rollback_detected" in status["warnings"]
