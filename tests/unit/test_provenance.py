from __future__ import annotations

from pathlib import Path

import pytest

from mjepa.exceptions import ArtifactError
from mjepa.provenance import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_bytes,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)


def test_canonical_json_and_hash_are_deterministic(tmp_path: Path) -> None:
    obj_a = {"b": 1, "a": [True, None, 1.5]}
    obj_b = {"a": [True, None, 1.5], "b": 1}
    assert canonical_json_bytes(obj_a) == canonical_json_bytes(obj_b)
    assert canonical_json_sha256(obj_a) == canonical_json_sha256(obj_b)
    assert canonical_json_sha256(obj_a) == sha256_bytes(b'{"a":[true,null,1.5],"b":1}')
    with pytest.raises(ArtifactError):
        canonical_json_bytes({"x": float("nan")})
    with pytest.raises(ArtifactError):
        canonical_json_bytes({"x": float("inf")})


def test_atomic_writes_and_hashes(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "value.txt"
    digest = atomic_write_bytes(target, b"hello\n")
    assert digest == sha256_file(target) == sha256_bytes(b"hello\n")
    assert target.read_bytes() == b"hello\n"
    assert list(target.parent.glob("*.tmp")) == []

    with pytest.raises(ArtifactError, match="refusing to overwrite"):
        atomic_write_bytes(target, b"different", overwrite=False)

    manifest_path = tmp_path / "manifest.json"
    manifest_hash = atomic_write_json(manifest_path, {"z": 1, "a": 2})
    assert manifest_path.read_text(encoding="utf-8") == '{"a":2,"z":1}\n'
    assert manifest_hash == sha256_file(manifest_path)

    jsonl_path = tmp_path / "rows.jsonl"
    rows_hash, byte_count = atomic_write_jsonl(
        jsonl_path,
        ({"b": index, "a": "x"} for index in range(3)),
    )
    assert byte_count == jsonl_path.stat().st_size
    assert rows_hash == sha256_file(jsonl_path)
    assert jsonl_path.read_text(encoding="utf-8").splitlines()[0] == '{"a":"x","b":0}'


def test_atomic_write_failure_cleans_temp_file(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "out.bin"
    target.mkdir()  # os.replace to a directory fails on all supported platforms
    with pytest.raises(OSError):
        atomic_write_bytes(target, b"data")
    assert list(tmp_path.glob("*.tmp")) == []
