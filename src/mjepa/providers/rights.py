"""Strict rights manifest, permission intersection and deletion dry-run policy."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from ..config import parse_json_strict
from ..exceptions import ConfigError
from ..provenance import canonical_json_sha256
from .base import ProviderRightsError

PERMISSION_FLAGS: tuple[str, ...] = (
    "real_data",
    "storage",
    "train",
    "derived",
    "cloud",
    "external",
    "export",
)

RIGHTS_STATUSES: frozenset[str] = frozenset(
    {"APPROVED", "BLOCKED_REAL_DATA", "DENIED", "EXPIRED"}
)

ALLOWED_MANIFEST_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "scope_id",
        "provider",
        "status",
        "permissions",
        "owner",
        "source",
        "terms_url",
        "terms_version",
        "approval_reference",
        "approved_by",
        "approved_at",
        "expires_at",
        "storage_locations",
        "third_parties",
        "retention_action",
        "prohibited_operations",
        "notes",
    }
)

REQUIRED_MANIFEST_KEYS: frozenset[str] = frozenset(
    {"schema_version", "scope_id", "provider", "status", "permissions"}
)

OPERATION_PERMISSION_MAP: dict[str, str] = {
    "real_data": "real_data",
    "probe": "real_data",
    "storage": "storage",
    "store": "storage",
    "train": "train",
    "derived": "derived",
    "cloud": "cloud",
    "external": "external",
    "export": "export",
}


def _parse_iso_timestamp(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ConfigError(f"invalid ISO timestamp in rights manifest: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_expiry_bound(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("rights manifest expires_at must be a non-empty ISO date/datetime")
    text = value.strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            day = date.fromisoformat(text)
        except ValueError as exc:
            raise ConfigError(f"invalid rights expiry date: {text!r}") from exc
        # A date-only expiry remains valid through the end of that UTC day.
        return datetime.combine(day + timedelta(days=1), time.min, tzinfo=UTC)
    return _parse_iso_timestamp(text)


@dataclass(frozen=True)
class RightsManifest:
    """Validated rights scope. Missing/expired/unapproved scopes deny operations."""

    schema_version: str
    scope_id: str
    provider: str
    status: str
    permissions: dict[str, bool]
    owner: str | None = None
    source: str | None = None
    terms_url: str | None = None
    terms_version: str | None = None
    approval_reference: str | None = None
    approved_by: str | None = None
    approved_at: str | None = None
    expires_at: str | None = None
    storage_locations: tuple[str, ...] = field(default_factory=tuple)
    third_parties: tuple[str, ...] = field(default_factory=tuple)
    retention_action: str | None = None
    prohibited_operations: tuple[str, ...] = field(default_factory=tuple)
    notes: str | None = None

    @classmethod
    def from_dict(cls, payload: Any) -> RightsManifest:
        if not isinstance(payload, dict):
            raise ConfigError("rights manifest must be a JSON object")
        keys = set(payload)
        missing = REQUIRED_MANIFEST_KEYS - keys
        extra = keys - ALLOWED_MANIFEST_KEYS
        if missing:
            raise ConfigError(f"rights manifest missing fields: {sorted(missing)}")
        if extra:
            raise ConfigError(f"rights manifest unknown fields: {sorted(extra)}")
        schema_version = payload["schema_version"]
        if schema_version != "1.0":
            raise ConfigError("rights manifest schema_version must be '1.0'")
        scope_id = payload["scope_id"]
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ConfigError("rights manifest scope_id must be non-empty")
        provider = payload["provider"]
        if not isinstance(provider, str) or not provider.strip():
            raise ConfigError("rights manifest provider must be non-empty")
        status = payload["status"]
        if status not in RIGHTS_STATUSES:
            raise ConfigError(f"invalid rights manifest status: {status!r}")

        permissions_raw = payload["permissions"]
        if not isinstance(permissions_raw, dict):
            raise ConfigError("rights manifest permissions must be an object")
        unknown_permissions = set(permissions_raw) - set(PERMISSION_FLAGS)
        if unknown_permissions:
            raise ConfigError(
                f"rights manifest unknown permission flags: {sorted(unknown_permissions)}"
            )
        permissions: dict[str, bool] = {}
        for flag in PERMISSION_FLAGS:
            value = permissions_raw.get(flag, False)
            if not isinstance(value, bool):
                raise ConfigError(f"rights manifest permission {flag} must be boolean")
            permissions[flag] = value

        expires_at = payload.get("expires_at")
        if expires_at is not None:
            _parse_expiry_bound(expires_at)
        for key in (
            "owner",
            "source",
            "terms_url",
            "terms_version",
            "approval_reference",
            "approved_by",
            "approved_at",
            "retention_action",
            "notes",
        ):
            value = payload.get(key)
            if value is not None and not isinstance(value, str):
                raise ConfigError(f"rights manifest {key} must be a string or null")
        for key in ("storage_locations", "third_parties", "prohibited_operations"):
            value = payload.get(key, [])
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ConfigError(f"rights manifest {key} must be a list of strings")
        return cls(
            schema_version=schema_version,
            scope_id=scope_id.strip(),
            provider=provider.strip(),
            status=status,
            permissions=permissions,
            owner=payload.get("owner"),
            source=payload.get("source"),
            terms_url=payload.get("terms_url"),
            terms_version=payload.get("terms_version"),
            approval_reference=payload.get("approval_reference"),
            approved_by=payload.get("approved_by"),
            approved_at=payload.get("approved_at"),
            expires_at=expires_at,
            storage_locations=tuple(payload.get("storage_locations", [])),
            third_parties=tuple(payload.get("third_parties", [])),
            retention_action=payload.get("retention_action"),
            prohibited_operations=tuple(payload.get("prohibited_operations", [])),
            notes=payload.get("notes"),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> RightsManifest:
        manifest_path = Path(path)
        try:
            text = manifest_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"cannot read rights manifest {manifest_path}: {exc}") from exc
        return cls.from_dict(parse_json_strict(text))

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(
            {
                "schema_version": self.schema_version,
                "scope_id": self.scope_id,
                "provider": self.provider,
                "status": self.status,
                "permissions": self.permissions,
                "approval_reference": self.approval_reference,
                "expires_at": self.expires_at,
            }
        )

    def is_expired(self, *, now: datetime | None = None) -> bool:
        if self.expires_at is None:
            return True
        current = (now or datetime.now(UTC)).astimezone(UTC)
        return current >= _parse_expiry_bound(self.expires_at)

    def effective_permissions(self, *, now: datetime | None = None) -> dict[str, bool]:
        """Fail closed: non-approved, missing expiry/reference or expired => all false."""

        if self.status != "APPROVED":
            return {flag: False for flag in PERMISSION_FLAGS}
        if not self.approval_reference or not self.approval_reference.strip():
            return {flag: False for flag in PERMISSION_FLAGS}
        if self.expires_at is None or self.is_expired(now=now):
            return {flag: False for flag in PERMISSION_FLAGS}
        return dict(self.permissions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scope_id": self.scope_id,
            "provider": self.provider,
            "status": self.status,
            "permissions": dict(self.permissions),
            "owner": self.owner,
            "source": self.source,
            "terms_url": self.terms_url,
            "terms_version": self.terms_version,
            "approval_reference": self.approval_reference,
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "expires_at": self.expires_at,
            "storage_locations": list(self.storage_locations),
            "third_parties": list(self.third_parties),
            "retention_action": self.retention_action,
            "prohibited_operations": list(self.prohibited_operations),
            "notes": self.notes,
        }


def intersect_permissions(
    scopes: Iterable[RightsManifest | Mapping[str, bool]],
    *,
    now: datetime | None = None,
) -> dict[str, bool]:
    """Return the strict intersection of all input privileges."""

    scope_list = list(scopes)
    if not scope_list:
        return {flag: False for flag in PERMISSION_FLAGS}
    intersection = {flag: True for flag in PERMISSION_FLAGS}
    for scope in scope_list:
        if isinstance(scope, RightsManifest):
            permissions = scope.effective_permissions(now=now)
        else:
            permissions = {
                flag: bool(scope.get(flag, False)) for flag in PERMISSION_FLAGS
            }
        for flag in PERMISSION_FLAGS:
            intersection[flag] = intersection[flag] and permissions[flag]
    return intersection


class RightsPolicy:
    """Collection of rights scopes with strict lookup and operation guards."""

    def __init__(
        self,
        manifests: Sequence[RightsManifest] = (),
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._now = now or (lambda: datetime.now(UTC))
        self._manifests: dict[str, RightsManifest] = {}
        for manifest in manifests:
            if manifest.scope_id in self._manifests:
                raise ConfigError(f"duplicate rights scope_id: {manifest.scope_id}")
            self._manifests[manifest.scope_id] = manifest

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> RightsPolicy:
        manifest = RightsManifest.from_file(path)
        return cls([manifest], now=now)

    @classmethod
    def from_dict(cls, payload: Any, *, now: Callable[[], datetime] | None = None) -> RightsPolicy:
        if isinstance(payload, dict) and "manifests" in payload:
            raw_manifests = payload["manifests"]
            if not isinstance(raw_manifests, list):
                raise ConfigError("rights manifest bundle must contain a list")
            return cls([RightsManifest.from_dict(item) for item in raw_manifests], now=now)
        return cls([RightsManifest.from_dict(payload)], now=now)

    @classmethod
    def from_file_path(cls, path: str | Path | None) -> RightsPolicy:
        if path is None:
            return cls()
        manifest_path = Path(path)
        if not manifest_path.exists():
            return cls()
        return cls.from_file(manifest_path)

    def manifests(self) -> tuple[RightsManifest, ...]:
        return tuple(self._manifests.values())

    def resolve_scope(
        self,
        *,
        provider: str | None = None,
        scope_id: str | None = None,
    ) -> RightsManifest | None:
        if scope_id is not None:
            return self._manifests.get(scope_id)
        if provider is None:
            return None
        candidates = [
            manifest
            for manifest in self._manifests.values()
            if manifest.provider == provider
        ]
        if len(candidates) != 1:
            return None
        return candidates[0]

    def scope_id_for(self, provider: str) -> str | None:
        manifest = self.resolve_scope(provider=provider)
        return None if manifest is None else manifest.scope_id

    def status_for(
        self,
        *,
        provider: str | None = None,
        scope_id: str | None = None,
    ) -> str:
        manifest = self.resolve_scope(provider=provider, scope_id=scope_id)
        if manifest is None:
            return "BLOCKED_REAL_DATA"
        if manifest.status != "APPROVED":
            return manifest.status
        if manifest.is_expired(now=self._now()):
            return "EXPIRED"
        if not manifest.approval_reference:
            return "BLOCKED_REAL_DATA"
        return "APPROVED"

    def effective_permissions(
        self,
        *,
        provider: str | None = None,
        scope_id: str | None = None,
    ) -> dict[str, bool]:
        manifest = self.resolve_scope(provider=provider, scope_id=scope_id)
        if manifest is None:
            return {flag: False for flag in PERMISSION_FLAGS}
        return manifest.effective_permissions(now=self._now())

    def allows(
        self,
        operation: str,
        *,
        provider: str | None = None,
        scope_id: str | None = None,
    ) -> bool:
        flag = OPERATION_PERMISSION_MAP.get(operation)
        if flag is None:
            return False
        return self.effective_permissions(provider=provider, scope_id=scope_id)[flag]

    def require(
        self,
        operation: str,
        *,
        provider: str | None = None,
        scope_id: str | None = None,
    ) -> RightsManifest:
        flag = OPERATION_PERMISSION_MAP.get(operation)
        if flag is None:
            raise ProviderRightsError(f"unknown rights operation: {operation}")
        manifest = self.resolve_scope(provider=provider, scope_id=scope_id)
        if manifest is None:
            raise ProviderRightsError(
                f"missing rights scope for provider={provider!r} scope_id={scope_id!r}"
            )
        effective = manifest.effective_permissions(now=self._now())
        if not effective[flag]:
            raise ProviderRightsError(
                f"rights scope {manifest.scope_id!r} does not permit operation {operation!r}"
            )
        return manifest

    def intersect(
        self,
        scope_ids: Sequence[str],
        *,
        now: datetime | None = None,
    ) -> dict[str, bool]:
        manifests: list[RightsManifest] = []
        for scope_id in scope_ids:
            manifest = self._manifests.get(scope_id)
            if manifest is None:
                return {flag: False for flag in PERMISSION_FLAGS}
            manifests.append(manifest)
        return intersect_permissions(manifests, now=now or self._now())

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifests": [manifest.to_dict() for manifest in self.manifests()],
        }


@dataclass(frozen=True)
class DeletionEntry:
    path: str
    sha256: str | None
    scope_id: str
    bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "scope_id": self.scope_id,
            "bytes": self.bytes,
        }


@dataclass(frozen=True)
class DeletionPlan:
    scope_id: str
    dry_run: bool
    entries: tuple[DeletionEntry, ...]
    confirmation_required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id,
            "dry_run": self.dry_run,
            "confirmation_required": self.confirmation_required,
            "file_count": len(self.entries),
            "total_bytes": sum(entry.bytes for entry in self.entries),
            "entries": [entry.to_dict() for entry in self.entries],
        }


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def plan_deletion_dry_run(
    root: str | Path,
    scope_id: str,
    *,
    now: datetime | None = None,
) -> DeletionPlan:
    """List artifacts whose manifest lineage matches scope_id; never deletes anything."""

    if not scope_id or not scope_id.strip():
        raise ProviderRightsError("scope_id is required for deletion dry-run")
    root_path = Path(root)
    if not root_path.exists() or not root_path.is_dir():
        return DeletionPlan(scope_id=scope_id, dry_run=True, entries=())
    entries: dict[Path, DeletionEntry] = {}
    for manifest_path in sorted(root_path.rglob("manifest.json")):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        manifest_scope = payload.get("rights_scope_id", payload.get("scope_id"))
        if manifest_scope != scope_id:
            continue
        files_payload = payload.get("files")
        candidates: list[Path] = []
        if isinstance(files_payload, dict):
            for name in files_payload:
                if isinstance(name, str):
                    candidate = manifest_path.parent / name
                    if candidate.is_file():
                        candidates.append(candidate)
        if not candidates:
            candidates.append(manifest_path)
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in entries:
                continue
            entries[resolved] = DeletionEntry(
                path=str(candidate),
                sha256=_sha256_file(candidate),
                scope_id=scope_id,
                bytes=candidate.stat().st_size,
            )
    return DeletionPlan(
        scope_id=scope_id,
        dry_run=True,
        entries=tuple(entries[path] for path in sorted(entries)),
        confirmation_required=True,
    )


def apply_deletion_plan(plan: DeletionPlan, *, operator_approved: bool) -> None:
    """No automated destructive deletion: operator must perform reviewed action."""

    if not plan.dry_run:
        raise ProviderRightsError("only dry-run deletion plans are supported in M01")
    if not operator_approved:
        raise ProviderRightsError("operator confirmation is required for deletion")
    raise ProviderRightsError(
        "actual deletion is intentionally not automated in M01; "
        "operator must apply the confirmed dry-run plan manually"
    )


def clone_manifest(manifest: RightsManifest) -> RightsManifest:
    """Return a defensive copy for tests/callers."""

    return RightsManifest.from_dict(copy.deepcopy(manifest.to_dict()))
