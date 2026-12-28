"""Shared typed interfaces for MJEPA boundaries.

Only lightweight, dependency-free types live here so every later module can
import them without circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]
type SyntheticMode = Literal["signal", "null"]

SYNTHETIC_RIGHTS_SCOPE = "synthetic-local"
OPERATOR_RIGHTS_SCOPE = "theta_v3-operator-authorized-local-2026-12-28"
SYNTHETIC_SOURCE_ID = "synthetic"
SYNTHETIC_SCHEMA_VERSION = "1.0.0"
SYNTHETIC_SOURCE_REVISION = "synthetic-v1"
SYNTHETIC_ASSETS: tuple[str, ...] = ("SYN_A", "SYN_B", "SYN_C")
SYNTHETIC_START_DATE = "2024-01-02"


@dataclass(frozen=True)
class LoadedConfig:
    """A validated configuration with its canonical hash and safe root."""

    path: Path
    root: Path
    raw: dict[str, object]
    sha256: str
    data_dir: Path
    artifact_dir: Path


@dataclass(frozen=True)
class ArtifactFile:
    """One content-addressed file entry in a manifest."""

    name: str
    sha256: str
    rows: int | None
    bytes: int


@dataclass(frozen=True)
class ArtifactManifest:
    """Immutable manifest metadata. No wall-clock values are required."""

    schema_version: str
    artifact_type: str
    content_sha256: str
    synthetic: bool
    rights_scope_id: str
    files: dict[str, ArtifactFile]
    metadata: dict[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class SyntheticGenerationResult:
    """Result returned by the deterministic synthetic fixture generator."""

    output_dir: Path
    manifest_path: Path
    manifest_sha256: str
    content_sha256: str
    file_hashes: dict[str, str]
    row_counts: dict[str, int]
    sessions: int
    seed: int
    mode: SyntheticMode
