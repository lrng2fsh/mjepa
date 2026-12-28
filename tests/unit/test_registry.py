from __future__ import annotations

from pathlib import Path

import pytest

from mjepa.config import load_config
from mjepa.exceptions import ConfigError, GateError, ValidationError
from mjepa.registry import (
    Registry,
    build_research_queue,
    init_registry,
    registry_list,
    validate_experiment_record,
)


def _run_record(
    run_id: str = "run-001",
    *,
    status: str = "REGISTERED",
    rights_scope_id: str = "synthetic-local",
    artifact_hashes: dict[str, str] | None = None,
) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "hypothesis_id": "H1",
        "status": status,
        "synthetic": True,
        "code_revision": "abc123",
        "config_sha256": "a" * 64,
        "feature_sha256": "b" * 64,
        "dataset_sha256": "c" * 64,
        "split_sha256": "d" * 64,
        "environment_sha256": "e" * 64,
        "rights_scope_id": rights_scope_id,
        "seed": 42,
        "model_id": "B2_ridge:full",
        "started_at": "2026-12-28T00:00:00Z",
        "budget_usd": 0.0,
        "cost_usd": 0.0,
        "artifact_hashes": artifact_hashes or {},
    }


def test_registry_migration_and_listing_idempotent(tmp_path: Path, tmp_config: Path) -> None:
    config = load_config(tmp_config)
    first = init_registry(config)
    assert first["status"] == "initialized"
    assert first["schema_version"] == 1
    second = init_registry(config)
    assert second["previous_version"] == 1
    state = registry_list(config)
    assert state["status"] == "ok"
    assert state["schema_version"] == 1
    assert state["run_count"] == 0 and state["failed_trial_count"] == 0
    assert state["event_count"] >= 1
    assert Path(first["registry_path"]).is_file()


def test_hypothesis_duplicate_and_experiment_schema_validation(
    tmp_config: Path,
) -> None:
    config = load_config(tmp_config)
    registry = Registry(config)
    registry.migrate()
    proposed = registry.propose_hypothesis(
        "H1",
        title="Options add predictive information",
        rationale="quotes/IV may improve variance forecasts",
        falsification="no >=2% improvement",
        created_by="operator",
    )
    assert proposed["status"] == "proposed"
    with pytest.raises(ConfigError, match="duplicate"):
        registry.propose_hypothesis(
            "H1",
            title="Options add predictive information",
            rationale="quotes/IV may improve variance forecasts",
            falsification="no >=2% improvement",
            created_by="operator",
        )
    with pytest.raises(GateError, match="cannot propose"):
        registry.propose_hypothesis(
            "H2",
            title="x",
            rationale="x",
            falsification="x",
            created_by="model",
        )

    record = _run_record()
    validate_experiment_record(record)
    bad = dict(record)
    bad["config_sha256"] = "not-a-hash"
    with pytest.raises(ValidationError, match="config_sha256"):
        validate_experiment_record(bad)
    bad = dict(record)
    bad["unexpected"] = 1
    with pytest.raises(ValidationError, match="unknown fields"):
        validate_experiment_record(bad)
    bad = dict(record)
    bad["budget_usd"] = -1.0
    with pytest.raises(ValidationError, match="budget_usd"):
        validate_experiment_record(bad)
    bad = dict(record)
    bad["started_at"] = "2026-12-28T00:00:00"
    with pytest.raises(ValidationError, match="timezone"):
        validate_experiment_record(bad)


def test_run_registration_transitions_events_and_no_self_approval(
    tmp_config: Path,
) -> None:
    config = load_config(tmp_config)
    registry = Registry(config)
    registry.migrate()
    registered = registry.register_run(_run_record(), created_by="operator")
    assert registered["event"] == "REGISTERED"
    with pytest.raises(ConfigError, match="duplicate run_id"):
        registry.register_run(_run_record(), created_by="operator")
    with pytest.raises(GateError, match="cannot register"):
        registry.register_run(_run_record("run-model"), created_by="agent")

    with pytest.raises(ConfigError, match="invalid transition"):
        registry.transition_run("run-001", "COMPLETE", actor="operator", reason="skip")
    registry.transition_run("run-001", "RUNNING", actor="operator", reason="start")
    registry.transition_run("run-001", "COMPLETE", actor="operator", reason="done")
    with pytest.raises(GateError, match="proposer cannot self-review"):
        registry.transition_run("run-001", "REVIEWED", actor="operator", reason="review")
    approval = registry.record_approval(
        subject_type="run",
        subject_id="run-001",
        gate="INDEPENDENT_REVIEW",
        decision="APPROVE",
        reviewer="reviewer",
        reason="artifact and science checks",
        manifest_hash="f" * 64,
    )
    assert approval["decision"] == "APPROVE"
    with pytest.raises(GateError, match="cannot self-approve"):
        registry.record_approval(
            subject_type="run",
            subject_id="run-001",
            gate="APPROVED_RESEARCH",
            decision="APPROVE",
            reviewer="model",
            reason="self",
            manifest_hash="f" * 64,
        )
    with pytest.raises(GateError, match="own run"):
        registry.record_approval(
            subject_type="run",
            subject_id="run-001",
            gate="APPROVED_RESEARCH",
            decision="APPROVE",
            reviewer="operator",
            reason="self",
            manifest_hash="f" * 64,
        )
    registry.transition_run("run-001", "REVIEWED", actor="reviewer", reason="reviewed")
    with pytest.raises(GateError, match="independent approval"):
        registry.transition_run(
            "run-001", "APPROVED_RESEARCH", actor="reviewer", reason="approve"
        )
    registry.record_approval(
        subject_type="run",
        subject_id="run-001",
        gate="APPROVED_RESEARCH",
        decision="APPROVE",
        reviewer="reviewer",
        reason="approved offline research",
        manifest_hash="f" * 64,
    )
    registry.transition_run(
        "run-001", "APPROVED_RESEARCH", actor="reviewer", reason="approved"
    )
    state = registry.list_state()
    assert state["run_count"] == 1
    assert state["runs"][0]["status"] == "APPROVED_RESEARCH"
    assert state["event_count"] >= 7
    with pytest.raises(GateError, match="cannot transition"):
        registry.transition_run("run-001", "RETIRED", actor="assistant", reason="auto")


def test_artifact_registration_rejects_edit_and_missing_file(
    tmp_path: Path, tmp_config: Path
) -> None:
    config = load_config(tmp_config)
    registry = Registry(config)
    registry.migrate()
    registry.register_run(_run_record(), created_by="operator")
    artifact = tmp_path / "prediction.parquet"
    artifact.write_bytes(b"synthetic-artifact-v1")
    first = registry.register_artifact(
        "run-001",
        artifact_key="predictions",
        path=artifact,
        kind="predictions",
        rights_scope_id="synthetic-local",
    )
    assert len(first["artifact_hash"]) == 64
    artifact.write_bytes(b"synthetic-artifact-v2")
    with pytest.raises(ConfigError, match="cannot edit"):
        registry.register_artifact(
            "run-001",
            artifact_key="predictions",
            path=artifact,
            kind="predictions",
            rights_scope_id="synthetic-local",
        )
    with pytest.raises(ConfigError, match="missing"):
        registry.register_artifact(
            "run-001",
            artifact_key="missing",
            path=tmp_path / "does-not-exist",
            kind="predictions",
            rights_scope_id="synthetic-local",
        )


def test_plan_only_research_queue(tmp_config: Path) -> None:
    config = load_config(tmp_config)
    queue = build_research_queue(config, dry_run=True)
    assert queue["dry_run"] is True
    assert queue["writes"] is False
    assert [item["hypothesis_id"] for item in queue["items"]] == ["H1", "H3", "H2"]
    assert queue["real_data_blocked"] is False
    assert queue["scientific_pass"] is False
    with pytest.raises(GateError, match="review workflow"):
        build_research_queue(config, dry_run=False)


def test_approval_for_other_subject_cannot_approve_run(tmp_config: Path) -> None:
    registry = Registry(load_config(tmp_config))
    registry.migrate()
    registry.register_run(_run_record(), created_by="worker")
    registry.transition_run("run-001", "RUNNING", actor="operator", reason="start")
    registry.transition_run("run-001", "COMPLETE", actor="operator", reason="done")
    registry.record_approval(
        subject_type="hypothesis",
        subject_id="run-001",
        gate="APPROVED_RESEARCH",
        decision="APPROVE",
        reviewer="reviewer",
        reason="different subject",
        manifest_hash="f" * 64,
    )
    registry.transition_run("run-001", "REVIEWED", actor="reviewer", reason="review")
    with pytest.raises(GateError, match="independent approval"):
        registry.transition_run(
            "run-001", "APPROVED_RESEARCH", actor="reviewer", reason="approve"
        )
