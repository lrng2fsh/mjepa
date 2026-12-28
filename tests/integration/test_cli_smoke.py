from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.conftest import REPO_ROOT


def test_cli_module_subprocess_smoke() -> None:
    validate = subprocess.run(
        [
            sys.executable,
            "-m",
            "mjepa.cli",
            "config",
            "validate",
            "--config",
            str(REPO_ROOT / "configs" / "v1.json"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert validate.returncode == 0, validate.stderr
    payload = json.loads(validate.stdout)
    assert payload["status"] == "valid"
    assert payload["sha256"] == "08bbc42c864e2069a11cea259a7dff8d3d18f88c67c6682258acbc15f654c50e"

    doctor = subprocess.run(
        [
            sys.executable,
            "-m",
            "mjepa.cli",
            "doctor",
            "--config",
            str(REPO_ROOT / "configs" / "v1.json"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert doctor.returncode == 0, doctor.stderr
    report = json.loads(doctor.stdout)
    assert report["network"]["outbound_connections_made"] == 0
    assert report["torch"]["installed"] in {True, False}
    assert Path(REPO_ROOT / "configs" / "v1.json").is_file()
