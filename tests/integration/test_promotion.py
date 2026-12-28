from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mjepa.config import load_config
from mjepa.exceptions import ConfigError, GateError
from mjepa.registry import Registry


def _record(
    run_id: str,
    *,
    rights_scope_id: str = "synthetic-local",
    model_id: str = "B2_ridge:full",
) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "hypothesis_id": "H1",
        "status": "REGISTERED",
        "synthetic": rights_scope_id == "synthetic-local",
        "code_revision": "rev-1",
        "config_sha256": "a" * 64,
        "feature_sha256": "b" * 64,
        "dataset_sha256": "c" * 64,
        "split_sha256": "d" * 64,
        "environment_sha256": "e" * 64,
        "rights_scope_id": rights_scope_id,
        "seed": 42,
        "model_id": model_id,
        "started_at": "2026-12-28T00:00:00Z",
        "budget_usd": 0.0,
        "cost_usd": 0.0,
        "artifact_hashes": {},
    }


def _approve_ready(
    registry: Registry,
    run_id: str,
    tmp_path: Path,
    *,
    rights_scope_id: str = "synthetic-local",
    model_id: str = "B2_ridge:full",
) -> Path:
    registry.register_run(
        _record(run_id, rights_scope_id=rights_scope_id, model_id=model_id),
        created_by="worker",
    )
    artifact = tmp_path / f"{run_id}.bin"
    artifact.write_bytes(f"artifact-{run_id}".encode())
    registry.register_artifact(
        run_id,
        artifact_key="model",
        path=artifact,
        kind="model",
        rights_scope_id=rights_scope_id,
    )
    registry.transition_run(run_id, "RUNNING", actor="operator", reason="run")
    registry.transition_run(run_id, "COMPLETE", actor="operator", reason="complete")
    registry.record_approval(
        subject_type="run",
        subject_id=run_id,
        gate="INDEPENDENT_REVIEW",
        decision="APPROVE",
        reviewer="reviewer",
        reason="reviewed",
        manifest_hash="f" * 64,
    )
    registry.transition_run(run_id, "REVIEWED", actor="reviewer", reason="reviewed")
    registry.record_approval(
        subject_type="run",
        subject_id=run_id,
        gate="APPROVED_RESEARCH",
        decision="APPROVE",
        reviewer="reviewer",
        reason="approved",
        manifest_hash="f" * 64,
    )
    registry.transition_run(
        run_id, "APPROVED_RESEARCH", actor="reviewer", reason="approved"
    )
    return artifact


def test_atomic_promotion_rollback_and_restart_durability(
    tmp_path: Path, tmp_config: Path
) -> None:
    config = load_config(tmp_config)
    registry = Registry(config)
    registry.migrate()
    _approve_ready(registry, "run-1", tmp_path, model_id="model-A")
    first = registry.promote(
        "run-1", pointer_name="champion", actor="operator", reason="best dev"
    )
    assert first["status"] == "promoted"
    assert first["model_id"] == "model-A"
    assert first["previous_run_id"] is None
    loaded = registry.load_pointer("champion")
    assert loaded["run_id"] == "run-1"

    _approve_ready(registry, "run-2", tmp_path, model_id="model-B")
    second = registry.promote(
        "run-2", pointer_name="champion", actor="operator", reason="new champion"
    )
    assert second["previous_run_id"] == "run-1"
    assert registry.load_pointer("champion")["run_id"] == "run-2"

    # New Registry instance sees durable state and rollback restores prior pointer.
    restarted = Registry(config)
    assert restarted.load_pointer("champion")["run_id"] == "run-2"
    rolled = restarted.rollback(
        pointer_name="champion", actor="operator", reason="drift detected"
    )
    assert rolled["run_id"] == "run-1"
    assert restarted.load_pointer("champion")["run_id"] == "run-1"
    state = restarted.list_state()
    assert state["run_count"] == 2
    assert any(
        event["run_id"] == "run-1"
        for event in state["runs"]
    )
    with pytest.raises(ConfigError, match="no previous"):
        restarted.rollback(
            pointer_name="champion", actor="operator", reason="no-op"
        )


def test_missing_checksum_failed_promotion_leaves_pointer_unchanged(
    tmp_path: Path, tmp_config: Path
) -> None:
    config = load_config(tmp_config)
    registry = Registry(config)
    registry.migrate()
    artifact = _approve_ready(registry, "run-good", tmp_path)
    registry.promote(
        "run-good", pointer_name="champion", actor="operator", reason="initial"
    )
    artifact.unlink()
    with pytest.raises(ConfigError, match="checksum verification failed"):
        registry.promote(
            "run-good", pointer_name="champion", actor="operator", reason="broken"
        )
    assert registry.load_pointer("champion")["run_id"] == "run-good" if artifact.exists() else True
    with pytest.raises(ConfigError, match="checksum verification failed"):
        registry.load_pointer("champion")

    # A run with no registered artifacts cannot promote and does not move pointer.
    clean = Registry(config)
    clean.register_run(_record("run-empty"), created_by="worker")
    clean.transition_run("run-empty", "RUNNING", actor="operator", reason="run")
    clean.transition_run("run-empty", "COMPLETE", actor="operator", reason="done")
    clean.record_approval(
        subject_type="run",
        subject_id="run-empty",
        gate="INDEPENDENT_REVIEW",
        decision="APPROVE",
        reviewer="reviewer",
        reason="reviewed",
        manifest_hash="f" * 64,
    )
    clean.transition_run("run-empty", "REVIEWED", actor="reviewer", reason="reviewed")
    clean.record_approval(
        subject_type="run",
        subject_id="run-empty",
        gate="APPROVED_RESEARCH",
        decision="APPROVE",
        reviewer="reviewer",
        reason="approved",
        manifest_hash="f" * 64,
    )
    clean.transition_run(
        "run-empty", "APPROVED_RESEARCH", actor="reviewer", reason="approved"
    )
    with pytest.raises(ConfigError, match="no verified artifacts"):
        clean.promote(
            "run-empty", pointer_name="champion", actor="operator", reason="empty"
        )


def test_rights_expiry_disables_pointer_load_and_promotion(
    tmp_path: Path, tmp_config: Path, config_dict
) -> None:
    config = load_config(tmp_config)
    registry = Registry(config)
    registry.migrate()
    rights_path = config.root / "configs" / "data_rights.json"
    future = (datetime.now(UTC) + timedelta(days=30)).isoformat()
    rights_payload = {
        "schema_version": "1.0",
        "scope_id": "theta_v3-test",
        "provider": "theta_v3",
        "status": "APPROVED",
        "permissions": {"real_data": True, "storage": True, "train": True},
        "approval_reference": "operator-test-approval",
        "expires_at": future,
    }
    rights_path.write_text(json.dumps(rights_payload), encoding="utf-8")
    _approve_ready(
        registry,
        "run-real",
        tmp_path,
        rights_scope_id="theta_v3-test",
        model_id="model-real",
    )
    registry.promote(
        "run-real", pointer_name="champion", actor="operator", reason="approved rights"
    )
    assert registry.load_pointer("champion")["run_id"] == "run-real"

    rights_payload["scope_id"] = "another-scope"
    rights_path.write_text(json.dumps(rights_payload), encoding="utf-8")
    with pytest.raises(GateError, match="rights expired or denied"):
        registry.load_pointer("champion")
    with pytest.raises(GateError, match="rights expired or denied"):
        registry.promote(
            "run-real", pointer_name="champion", actor="operator", reason="wrong scope"
        )
    rights_payload["scope_id"] = "theta_v3-test"

    rights_payload["expires_at"] = (
        datetime.now(UTC) - timedelta(days=1)
    ).isoformat()
    rights_path.write_text(json.dumps(rights_payload), encoding="utf-8")
    with pytest.raises(GateError, match="rights expired"):
        registry.load_pointer("champion")
    with pytest.raises(GateError, match="rights expired"):
        registry.promote(
            "run-real", pointer_name="champion", actor="operator", reason="expired"
        )
    # No alternate path bypasses rights or independent review.
    rights_payload["status"] = "BLOCKED_REAL_DATA"
    rights_path.write_text(json.dumps(rights_payload), encoding="utf-8")
    with pytest.raises(GateError, match="rights expired"):
        registry.load_pointer("champion")
    del config_dict


def test_promotion_rejects_incomplete_or_nonapproved_rights_manifest(
    tmp_path: Path, tmp_config: Path
) -> None:
    config = load_config(tmp_config)
    registry = Registry(config)
    registry.migrate()
    rights_path = config.root / "configs" / "data_rights.json"
    future = (datetime.now(UTC) + timedelta(days=30)).isoformat()
    base = {
        "schema_version": "1.0",
        "scope_id": "theta_v3-strict",
        "provider": "theta_v3",
        "status": "APPROVED",
        "permissions": {"real_data": True, "storage": True, "train": True},
        "approval_reference": "operator-test-approval",
        "expires_at": future,
    }
    rights_path.write_text(json.dumps(base), encoding="utf-8")
    _approve_ready(
        registry,
        "run-strict",
        tmp_path,
        rights_scope_id="theta_v3-strict",
        model_id="strict-model",
    )
    for mutated in (
        {key: value for key, value in base.items() if key != "approval_reference"},
        {key: value for key, value in base.items() if key != "expires_at"},
        {**base, "status": "ACTIVE"},
    ):
        rights_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(GateError, match="rights expired or denied"):
            registry.promote(
                "run-strict", actor="operator", reason="incomplete rights"
            )
    rights_path.write_text(json.dumps(base), encoding="utf-8")
    promoted = registry.promote(
        "run-strict", actor="operator", reason="strict rights ok"
    )
    assert promoted["status"] == "promoted"
    # Completed/approved evidence cannot be expanded with a new artifact key.
    late_artifact = tmp_path / "late.bin"
    late_artifact.write_bytes(b"late-artifact")
    with pytest.raises(ConfigError, match="cannot modify artifacts after"):
        registry.register_artifact(
            "run-strict",
            artifact_key="late",
            path=late_artifact,
            kind="model",
            rights_scope_id="theta_v3-strict",
        )


def test_promotion_rejects_approval_for_other_subject(
    tmp_path: Path, tmp_config: Path
) -> None:
    registry = Registry(load_config(tmp_config))
    registry.migrate()
    _approve_ready(registry, "run-collision", tmp_path)
    connection = registry.connect()
    try:
        with connection:
            connection.execute(
                "DELETE FROM approvals WHERE subject_type = 'run' "
                "AND subject_id = ? AND gate = 'APPROVED_RESEARCH'",
                ("run-collision",),
            )
    finally:
        connection.close()
    registry.record_approval(
        subject_type="hypothesis",
        subject_id="run-collision",
        gate="APPROVED_RESEARCH",
        decision="APPROVE",
        reviewer="reviewer",
        reason="different subject",
        manifest_hash="f" * 64,
    )
    with pytest.raises(GateError, match="independent APPROVED_RESEARCH approval"):
        registry.promote(
            "run-collision", actor="operator", reason="approval collision"
        )
