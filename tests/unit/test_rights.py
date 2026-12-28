from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mjepa.exceptions import ConfigError
from mjepa.providers import (
    ProviderRightsError,
    RightsManifest,
    RightsPolicy,
    apply_deletion_plan,
    intersect_permissions,
    plan_deletion_dry_run,
)
from tests.conftest import REPO_ROOT


def _manifest_dict(**overrides):
    payload = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "rights_approved_example.json").read_text(
            encoding="utf-8"
        )
    )
    payload.update(overrides)
    return payload


def test_rights_manifest_strict_validation_and_defaults() -> None:
    manifest = RightsManifest.from_dict(_manifest_dict())
    assert manifest.scope_id == "mock-theta-v3-approved"
    assert manifest.effective_permissions(now=datetime(2026, 12, 28, tzinfo=UTC))[
        "real_data"
    ]
    assert manifest.effective_permissions(now=datetime(2026, 12, 28, tzinfo=UTC))[
        "cloud"
    ] is False

    payload = _manifest_dict()
    del payload["expires_at"]
    del payload["approval_reference"]
    missing_optional = RightsManifest.from_dict(payload)
    assert not any(missing_optional.effective_permissions().values())

    missing_flag = copy.deepcopy(_manifest_dict())
    del missing_flag["permissions"]["export"]
    parsed = RightsManifest.from_dict(missing_flag)
    assert parsed.effective_permissions(now=datetime(2026, 1, 2, tzinfo=UTC))[
        "export"
    ] is False

    bad = copy.deepcopy(_manifest_dict())
    bad["permissions"]["unknown"] = True
    with pytest.raises(ConfigError, match="unknown permission"):
        RightsManifest.from_dict(bad)
    bad = copy.deepcopy(_manifest_dict())
    bad["permissions"]["real_data"] = "yes"
    with pytest.raises(ConfigError, match="must be boolean"):
        RightsManifest.from_dict(bad)
    bad = copy.deepcopy(_manifest_dict())
    del bad["scope_id"]
    with pytest.raises(ConfigError, match="missing fields"):
        RightsManifest.from_dict(bad)
    bad = copy.deepcopy(_manifest_dict())
    bad["extra"] = 1
    with pytest.raises(ConfigError, match="unknown fields"):
        RightsManifest.from_dict(bad)
    bad = copy.deepcopy(_manifest_dict())
    bad["status"] = "MAYBE"
    with pytest.raises(ConfigError, match="invalid rights manifest status"):
        RightsManifest.from_dict(bad)
    bad = copy.deepcopy(_manifest_dict())
    bad["expires_at"] = "not-a-date"
    with pytest.raises(ConfigError, match="invalid ISO"):
        RightsManifest.from_dict(bad)


def test_expiry_denies_and_date_only_expiry_is_end_of_day() -> None:
    manifest = RightsManifest.from_dict(_manifest_dict(expires_at="2026-12-27"))
    now = datetime(2026, 12, 27, 23, 59, tzinfo=UTC)
    assert manifest.effective_permissions(now=now)["real_data"] is True
    expired_now = datetime(2026, 12, 28, 0, 0, tzinfo=UTC)
    assert not any(manifest.effective_permissions(now=expired_now).values())
    assert manifest.is_expired(now=expired_now) is True
    policy = RightsPolicy([manifest], now=lambda: expired_now)
    assert policy.status_for(provider="theta_v3") == "EXPIRED"
    assert policy.allows("real_data", provider="theta_v3") is False
    with pytest.raises(ProviderRightsError, match="does not permit"):
        policy.require("real_data", provider="theta_v3")

    dt_manifest = RightsManifest.from_dict(
        _manifest_dict(expires_at="2026-12-28T12:00:00Z")
    )
    assert dt_manifest.is_expired(now=datetime(2026, 12, 28, 11, 59, tzinfo=UTC)) is False
    assert dt_manifest.is_expired(now=datetime(2026, 12, 28, 12, 0, tzinfo=UTC)) is True


def test_missing_scope_and_blocked_status_fail_closed() -> None:
    policy = RightsPolicy()
    assert policy.status_for(provider="theta_v3") == "BLOCKED_REAL_DATA"
    assert policy.scope_id_for("theta_v3") is None
    assert not any(policy.effective_permissions(provider="theta_v3").values())
    with pytest.raises(ProviderRightsError, match="missing rights scope"):
        policy.require("real_data", provider="theta_v3")

    blocked = RightsManifest.from_dict(_manifest_dict(status="BLOCKED_REAL_DATA"))
    blocked_policy = RightsPolicy([blocked])
    assert blocked_policy.status_for(provider="theta_v3") == "BLOCKED_REAL_DATA"
    with pytest.raises(ProviderRightsError):
        blocked_policy.require("real_data", provider="theta_v3")

    missing_ref = RightsManifest.from_dict(_manifest_dict(approval_reference=None))
    assert not any(missing_ref.effective_permissions().values())
    for operation, flag in (
        ("storage", "storage"),
        ("train", "train"),
        ("derived", "derived"),
        ("cloud", "cloud"),
        ("external", "external"),
        ("export", "export"),
    ):
        denied = _manifest_dict()
        denied["permissions"][flag] = False
        policy_denied = RightsPolicy([RightsManifest.from_dict(denied)])
        with pytest.raises(ProviderRightsError):
            policy_denied.require(operation, provider="theta_v3")


def test_permission_intersection_uses_all_inputs() -> None:
    all_true = _manifest_dict(scope_id="scope-all")
    limited = _manifest_dict(scope_id="scope-limited")
    limited["permissions"]["cloud"] = False
    limited["permissions"]["storage"] = False
    a = RightsManifest.from_dict(all_true)
    b = RightsManifest.from_dict(limited)
    now = datetime(2026, 12, 28, tzinfo=UTC)
    intersection = intersect_permissions([a, b], now=now)
    assert intersection["real_data"] is True
    assert intersection["storage"] is False
    assert intersection["cloud"] is False
    assert not any(intersect_permissions([], now=now).values())

    policy = RightsPolicy([a, b], now=lambda: now)
    assert policy.intersect(["scope-all", "scope-limited"])["storage"] is False
    assert not any(policy.intersect(["scope-all", "missing-scope"]).values())

    expired = RightsManifest.from_dict(
        _manifest_dict(scope_id="scope-expired", expires_at="2020-01-01")
    )
    assert not any(intersect_permissions([a, expired], now=now).values())


def test_default_rights_manifest_is_blocked_and_template_matches() -> None:
    manifest = RightsManifest.from_file(REPO_ROOT / "configs" / "data_rights.json")
    assert manifest.status == "BLOCKED_REAL_DATA"
    assert not any(manifest.effective_permissions().values())
    policy = RightsPolicy.from_file(REPO_ROOT / "configs" / "data_rights.json")
    assert policy.status_for(provider="theta_v3") == "BLOCKED_REAL_DATA"
    template = (REPO_ROOT / "templates" / "DATA-RIGHTS.md").read_text(encoding="utf-8")
    assert "operator-attested local scope" in template
    operator_scope = RightsManifest.from_file(
        REPO_ROOT / "configs" / "data_rights_operator.json"
    )
    assert operator_scope.status == "APPROVED"
    effective = operator_scope.effective_permissions(
        now=datetime(2026, 12, 28, tzinfo=UTC)
    )
    assert all(effective[key] for key in ("real_data", "storage", "derived", "train"))
    assert not any(effective[key] for key in ("cloud", "external", "export"))
    assert not any(
        operator_scope.effective_permissions(
            now=datetime(2027, 1, 1, tzinfo=UTC)
        ).values()
    )


def test_deletion_dry_run_lists_lineage_without_deleting(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifact-scope-a"
    artifact_dir.mkdir()
    data_file = artifact_dir / "rows.jsonl"
    data_file.write_text("synthetic\n", encoding="utf-8")
    manifest = {
        "rights_scope_id": "scope-a",
        "files": {"rows.jsonl": {"sha256": "x", "rows": 1, "bytes": 10}},
    }
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    other_dir = tmp_path / "artifact-scope-b"
    other_dir.mkdir()
    (other_dir / "manifest.json").write_text(
        json.dumps({"rights_scope_id": "scope-b", "files": {}}), encoding="utf-8"
    )
    plan = plan_deletion_dry_run(tmp_path, "scope-a")
    assert plan.dry_run is True
    assert plan.confirmation_required is True
    assert len(plan.entries) == 1
    assert Path(plan.entries[0].path) == data_file
    assert data_file.exists()
    assert plan.to_dict()["file_count"] == 1
    with pytest.raises(ProviderRightsError, match="operator confirmation"):
        apply_deletion_plan(plan, operator_approved=False)
    with pytest.raises(ProviderRightsError, match="not automated"):
        apply_deletion_plan(plan, operator_approved=True)
    assert data_file.exists()
    with pytest.raises(ProviderRightsError, match="scope_id"):
        plan_deletion_dry_run(tmp_path, "")
    assert plan_deletion_dry_run(tmp_path, "scope-missing").entries == ()
