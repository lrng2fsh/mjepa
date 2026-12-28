from __future__ import annotations

import json

from mjepa import cli
from mjepa.config import load_config
from mjepa.decision.policy import decision_check
from tests.conftest import REPO_ROOT


def test_cli_decision_local_and_mock_jev_no_network(capsys) -> None:
    assert (
        cli.main(
            [
                "decision",
                "check",
                "--config",
                "configs/v1.json",
                "--provider",
                "local",
                "--synthetic",
            ]
        )
        == 0
    )
    local = json.loads(capsys.readouterr().out)
    assert local["status"] == "ok"
    assert local["provider"] == "local"
    assert local["mock"] is False
    assert local["external_call_made"] is False
    assert local["decision"]["status"] == "OK"
    assert local["hard_constraints"]["feasible"] is True
    assert len(local["request_hash"]) == 64

    assert (
        cli.main(
            [
                "decision",
                "check",
                "--config",
                "configs/v1.json",
                "--provider",
                "jev",
                "--mock",
                "--synthetic",
            ]
        )
        == 0
    )
    mock = json.loads(capsys.readouterr().out)
    assert mock["status"] == "ok"
    assert mock["provider"] == "jev-mock"
    assert mock["mock"] is True
    assert mock["external_call_made"] is False
    assert mock["decision"]["provider_id"] == "jev-mock"
    assert mock["decision"]["cost_usd"] == 0.0


def test_live_jev_is_denied_by_default() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    assert cli_main_denied(config) == 3


def cli_main_denied(config) -> int:
    import contextlib
    import io

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = cli.main(
            [
                "decision",
                "check",
                "--config",
                str(config.path),
                "--provider",
                "jev",
                "--synthetic",
            ]
        )
    assert "denied" in stderr.getvalue()
    return code


def test_decision_check_output_hides_credentials_and_raw_payloads() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    report = decision_check(
        config, provider="jev", mock=True, synthetic=True
    )
    text = json.dumps(report)
    assert "api_key" not in text.lower()
    assert "secret" not in text.lower()
    assert report["notes"]
    assert report["decision"]["provider_id"] == "jev-mock"
