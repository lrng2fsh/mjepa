from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from mjepa import cli
from mjepa.exceptions import RightsError
from tests.conftest import REPO_ROOT, write_config_with_mutation


def test_config_validate_cli(capsys) -> None:
    exit_code = cli.main(
        ["config", "validate", "--config", str(REPO_ROOT / "configs" / "v1.json")]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "valid"
    assert payload["mode"] == "synthetic"
    assert payload["synthetic"] is True
    assert len(payload["sha256"]) == 64
    assert payload["external_permissions"] == {
        "real_data": False,
        "cloud": False,
        "external_decisions": False,
    }


def test_config_validate_cli_real_research_profile(capsys) -> None:
    exit_code = cli.main(
        [
            "config",
            "validate",
            "--config",
            str(REPO_ROOT / "configs" / "real_research.json"),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "valid"
    assert payload["mode"] == "real_research"
    assert payload["provider"] == "theta_sdk"
    assert payload["synthetic"] is False
    assert payload["external_permissions"] == {
        "real_data": True,
        "cloud": False,
        "external_decisions": False,
    }


def test_doctor_cli_reports_environment_without_network(capsys, monkeypatch) -> None:
    def blocked(*args, **kwargs):
        raise AssertionError("network access is forbidden during doctor")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)
    exit_code = cli.main(["doctor", "--config", str(REPO_ROOT / "configs" / "v1.json")])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["network"]["enabled"] is False
    assert payload["network"]["outbound_connections_made"] == 0
    assert payload["safety"]["provider"] == "synthetic"
    assert payload["safety"]["allow_real_data"] is False
    assert payload["clock_calendar"]["timezone_ok"] is True
    assert payload["clock_calendar"]["calendar_ok"] is True
    assert "python" in payload and "torch" in payload and "disk" in payload
    assert len(payload["package"]["config_sha256"]) == 64


def test_synthetic_generate_cli_reproducible(tmp_config: Path, capsys) -> None:
    args = [
        "synthetic",
        "generate",
        "--config",
        str(tmp_config),
        "--sessions",
        "1",
        "--seed",
        "42",
        "--mode",
        "signal",
    ]
    assert cli.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "generated"
    assert first["synthetic"] is True
    assert first["sessions"] == 1
    manifest_path = Path(first["manifest_path"])
    assert manifest_path.is_file()
    assert manifest_path.parent.name == "synthetic"
    assert (manifest_path.parent / "option_quotes.jsonl").is_file()
    assert first["content_sha256"] == json.loads(manifest_path.read_text(encoding="utf-8"))[
        "content_sha256"
    ]

    assert cli.main(args) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["content_sha256"] == first["content_sha256"]
    assert second["manifest_sha256"] == first["manifest_sha256"]
    assert second["file_hashes"] == first["file_hashes"]

    args_null = args[:-1] + ["null"]
    assert cli.main(args_null) == 0
    null_payload = json.loads(capsys.readouterr().out)
    assert null_payload["mode"] == "null"
    assert null_payload["content_sha256"] != first["content_sha256"]


def test_cli_error_exit_codes(tmp_path: Path, capsys, monkeypatch) -> None:
    invalid = write_config_with_mutation(
        tmp_path / "invalid", lambda c: c["surface"].__setitem__("rights", ["C"])
    )
    assert cli.main(["config", "validate", "--config", str(invalid)]) == 2
    assert "error" in capsys.readouterr().err

    assert cli.main(["config", "validate", "--config", str(tmp_path / "missing.json")]) == 2
    assert "error" in capsys.readouterr().err

    def raise_rights(*args, **kwargs):
        raise RightsError("rights blocked")

    monkeypatch.setattr(cli, "load_config", raise_rights)
    assert cli.main(["doctor", "--config", "ignored.json"]) == 3

    def raise_runtime(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "load_config", raise_runtime)
    assert cli.main(["doctor", "--config", "ignored.json"]) == 4


@pytest.mark.parametrize(
    "args",
    [
        ["train"],
        ["config"],
        ["config", "future-command"],
        ["synthetic"],
        ["synthetic", "generate", "--config", "x.json", "--mode", "bad"],
    ],
)
def test_unknown_or_unimplemented_commands_fail(args) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(args)
    assert exc_info.value.code == 2


def test_no_network_imports_or_provider_secret_reads() -> None:
    package_dir = REPO_ROOT / "src" / "mjepa"
    forbidden_imports = {
        "socket",
        "requests",
        "urllib",
        "urllib3",
        "http",
        "httpx",
        "aiohttp",
        "openai",
        "anthropic",
        "boto3",
        "theta",
    }
    for path in package_dir.glob("*.py"):
        tree = __import__("ast").parse(path.read_text(encoding="utf-8"))
        for node in __import__("ast").walk(tree):
            if isinstance(node, __import__("ast").Import):
                names = [alias.name.split(".")[0] for alias in node.names]
                assert not (set(names) & forbidden_imports), (path, names)
            elif isinstance(node, __import__("ast").ImportFrom):
                module = (node.module or "").split(".")[0]
                assert module not in forbidden_imports, (path, module)
        source = path.read_text(encoding="utf-8")
        assert "os.environ" not in source
        assert "getenv" not in source
        for key in ("THETA_", "OPENAI_", "ANTHROPIC_", "AWS_SECRET"):
            assert key not in source
