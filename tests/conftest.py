from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def config_dict() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "configs" / "v1.json").read_text(encoding="utf-8"))


@pytest.fixture
def config_dict_factory(config_dict: dict[str, Any]):
    def _make() -> dict[str, Any]:
        return copy.deepcopy(config_dict)

    return _make


@pytest.fixture
def tmp_config(tmp_path: Path, config_dict_factory) -> Path:
    root = tmp_path / "repo"
    config_dir = root / "configs"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "v1.json"
    config_path.write_text(
        json.dumps(config_dict_factory(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return config_path


def write_config_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_config_with_mutation(tmp_path: Path, mutator) -> Path:
    payload = json.loads((REPO_ROOT / "configs" / "v1.json").read_text(encoding="utf-8"))
    mutator(payload)
    root = tmp_path / "repo"
    path = root / "configs" / "v1.json"
    write_config_json(path, payload)
    return path
