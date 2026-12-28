"""Canonical JSON, hashing and atomic artifact write helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .exceptions import ArtifactError


def canonical_json_text(obj: Any) -> str:
    """Return deterministic UTF-8 sorted-key JSON with no NaN/Infinity."""

    try:
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactError(f"object is not canonical-JSON serializable: {exc}") from exc


def canonical_json_bytes(obj: Any) -> bytes:
    """Return canonical JSON as UTF-8 bytes."""

    return canonical_json_text(obj).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of exact bytes."""

    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return SHA-256 of exact UTF-8 text bytes."""

    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    """Hash a file in chunks without loading it all into memory."""

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ArtifactError(f"cannot read file for hashing: {path}: {exc}") from exc
    return digest.hexdigest()


def canonical_json_sha256(obj: Any) -> str:
    """SHA-256 of canonical UTF-8 sorted-key JSON bytes."""

    return sha256_bytes(canonical_json_bytes(obj))


def ensure_finite_number(value: float, *, name: str) -> float:
    """Reject NaN/Infinity at JSON/provenance boundaries."""

    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ArtifactError(f"{name} must be a finite number")
    return float(value)


def _write_temp_file(path: Path, chunks: Iterable[bytes]) -> tuple[Path, str, int]:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
    except OSError as exc:
        raise ArtifactError(f"cannot create temporary artifact for {path}: {exc}") from exc
    tmp_path = Path(tmp_name)
    digest = hashlib.sha256()
    size = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in chunks:
                if not isinstance(chunk, bytes):
                    raise ArtifactError("atomic write chunks must be bytes")
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path, digest.hexdigest(), size


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    overwrite: bool = True,
) -> str:
    """Atomically write exact bytes via temp file + rename; return SHA-256."""

    path = Path(path)
    if not overwrite and path.exists():
        raise ArtifactError(f"refusing to overwrite existing artifact: {path}")
    tmp_path, digest, _ = _write_temp_file(path, (data,))
    try:
        if not overwrite and path.exists():
            raise ArtifactError(f"refusing to overwrite existing artifact: {path}")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return digest


def atomic_write_text(
    path: Path,
    text: str,
    *,
    overwrite: bool = True,
) -> str:
    """Atomically write UTF-8 text."""

    return atomic_write_bytes(path, text.encode("utf-8"), overwrite=overwrite)


def atomic_write_json(
    path: Path,
    obj: Any,
    *,
    canonical: bool = True,
    overwrite: bool = True,
) -> str:
    """Atomically write deterministic JSON to disk and return SHA-256."""

    if canonical:
        text = canonical_json_text(obj)
    else:
        text = json.dumps(
            obj,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
    return atomic_write_text(path, text + "\n", overwrite=overwrite)


def atomic_write_jsonl(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool = True,
) -> tuple[str, int]:
    """Stream deterministic canonical-JSONL rows atomically.

    Returns ``(sha256, byte_count)`` for the exact file bytes.
    """

    path = Path(path)
    if not overwrite and path.exists():
        raise ArtifactError(f"refusing to overwrite existing artifact: {path}")

    def _chunks() -> Iterable[bytes]:
        for row in rows:
            line = canonical_json_bytes(dict(row))
            yield line
            yield b"\n"

    tmp_path, digest, size = _write_temp_file(path, _chunks())
    try:
        if not overwrite and path.exists():
            raise ArtifactError(f"refusing to overwrite existing artifact: {path}")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return digest, size
