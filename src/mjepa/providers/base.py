"""Provider-neutral interfaces, typed errors, quotas and retry policy for M01."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..config import config_raw
from ..exceptions import BudgetError, ConfigError, MjepaError, RightsError
from ..types import LoadedConfig


class ProviderError(MjepaError):
    """Base error for provider contract/runtime failures."""

    exit_code = 4
    error_name = "provider_error"


class ProviderResponseError(ProviderError):
    """Malformed, unsupported or unexpected provider response."""

    error_name = "provider_response_error"


class ProviderUnavailableError(ProviderError):
    """Provider transport or terminal unavailable."""

    error_name = "provider_unavailable"


class ProviderRetryExhaustedError(ProviderError):
    """Bounded retry cap exhausted."""

    error_name = "provider_retry_exhausted"

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class UnsupportedCapabilityError(ConfigError):
    """Requested capability or provider is not supported by this contract."""

    error_name = "unsupported_capability"


class UnsupportedProviderError(ConfigError):
    """Unknown provider name."""

    error_name = "unsupported_provider"


class ProviderRightsError(RightsError):
    """Rights policy or explicit approval reference denies operation."""

    error_name = "provider_rights_blocked"


class ProviderQuotaError(BudgetError):
    """Request, byte or time quota would be exceeded."""

    error_name = "provider_quota_blocked"


class ProviderEntitlementError(ProviderRightsError):
    """Provider entitlement/rights error that must not be retried."""

    error_name = "provider_entitlement_blocked"


class ProviderHttpError(ProviderError):
    """HTTP status error with retry classification metadata."""

    error_name = "provider_http_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class CapabilityStatus:
    """One capability's documented and entitlement status."""

    name: str
    endpoint: str
    status: str
    reason: str
    entitlement: str | None = None
    synthetic: bool = False
    schema_version: str | None = None
    required_rights: tuple[str, ...] = ()
    documented_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "endpoint": self.endpoint,
            "status": self.status,
            "reason": self.reason,
            "entitlement": self.entitlement,
            "synthetic": self.synthetic,
            "schema_version": self.schema_version,
            "required_rights": list(self.required_rights),
            "documented_fields": list(self.documented_fields),
        }


@dataclass(frozen=True)
class CapabilityReport:
    """Provider capability/version/rights report."""

    provider: str
    provider_version: str
    synthetic: bool
    rights_status: str
    capabilities: dict[str, CapabilityStatus]
    blocked_reason: str | None = None
    parser_version: str | None = None
    schema_version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "provider_version": self.provider_version,
            "synthetic": self.synthetic,
            "rights_status": self.rights_status,
            "blocked_reason": self.blocked_reason,
            "parser_version": self.parser_version,
            "schema_version": self.schema_version,
            "capabilities": {
                name: entry.to_dict() for name, entry in sorted(self.capabilities.items())
            },
        }


@dataclass(frozen=True)
class RequestPlan:
    """Immutable, plan-only provider request description (no secrets or payloads)."""

    provider: str
    provider_version: str
    capability: str
    method: str
    endpoint: str
    url: str
    params: dict[str, str]
    request_hash: str
    rights_scope_id: str
    synthetic: bool = False
    dry_run: bool = True
    requires_approval: bool = True
    estimated_requests: int = 1
    estimated_bytes: int = 0
    max_retries: int = 3
    response_format: str = "csv"
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "provider_version": self.provider_version,
            "capability": self.capability,
            "method": self.method,
            "endpoint": self.endpoint,
            "url": self.url,
            "params": dict(sorted(self.params.items())),
            "request_hash": self.request_hash,
            "rights_scope_id": self.rights_scope_id,
            "synthetic": self.synthetic,
            "dry_run": self.dry_run,
            "requires_approval": self.requires_approval,
            "estimated_requests": self.estimated_requests,
            "estimated_bytes": self.estimated_bytes,
            "max_retries": self.max_retries,
            "response_format": self.response_format,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RawBatch:
    """Immutable raw provider response batch with provenance and no secrets."""

    provider: str
    provider_version: str
    schema_version: str
    capability: str
    request_hash: str
    rights_scope_id: str
    synthetic: bool
    fields: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    byte_count: int
    status_code: int = 200
    latency_ms: float | None = None
    parser_version: str | None = None

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def records(self) -> tuple[dict[str, Any], ...]:
        """Alias for rows for callers that use record-oriented terminology."""

        return self.rows

    def to_metadata(self) -> dict[str, Any]:
        """Sanitized metadata only; never includes raw rows or payload values."""

        return {
            "provider": self.provider,
            "provider_version": self.provider_version,
            "schema_version": self.schema_version,
            "capability": self.capability,
            "request_hash": self.request_hash,
            "rights_scope_id": self.rights_scope_id,
            "synthetic": self.synthetic,
            "fields": list(self.fields),
            "row_count": self.row_count,
            "byte_count": self.byte_count,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "parser_version": self.parser_version,
        }


@dataclass(frozen=True)
class HttpResponse:
    """Transport-level response returned by a mock or loopback transport."""

    status_code: int
    body: bytes
    headers: dict[str, str] = field(default_factory=dict)
    latency_ms: float | None = None


@runtime_checkable
class Transport(Protocol):
    """Minimal HTTP-like transport protocol for bounded provider execution."""

    def request(
        self,
        method: str,
        url: str,
        *,
        timeout_seconds: float,
        max_bytes: int,
    ) -> HttpResponse: ...


@dataclass(frozen=True)
class ProviderLimits:
    """Bounded request/byte/time/concurrency limits derived from config."""

    max_requests: int = 100
    max_response_bytes: int = 5_000_000
    max_total_bytes: int = 50_000_000
    max_total_seconds: float = 30.0
    max_concurrency: int = 1
    timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        if self.max_requests < 0:
            raise ProviderQuotaError("max_requests must be non-negative")
        if self.max_response_bytes <= 0 or self.max_total_bytes <= 0:
            raise ProviderQuotaError("byte limits must be positive")
        if self.max_total_seconds <= 0 or self.timeout_seconds <= 0:
            raise ProviderQuotaError("time limits must be positive")
        if self.max_concurrency != 1:
            raise ProviderQuotaError("M01 provider concurrency must be exactly 1")


def provider_limits_from_config(
    config: LoadedConfig | Mapping[str, Any],
    *,
    max_response_bytes: int = 5_000_000,
    max_total_bytes: int = 50_000_000,
    max_total_seconds: float = 30.0,
    timeout_seconds: float = 10.0,
) -> ProviderLimits:
    """Read request/disk/concurrency caps from validated config without expanding them."""

    raw = config_raw(config)
    limits = raw.get("limits")
    if not isinstance(limits, Mapping):
        raise ProviderQuotaError("validated limits section is missing")
    max_requests = int(limits["max_pilot_requests"])
    configured_concurrency = int(limits["provider_concurrency"])
    if configured_concurrency < 1:
        raise ProviderQuotaError("provider_concurrency must be >= 1")
    disk_bytes = int(float(limits["max_disk_gb_decimal"]) * 1_000_000_000)
    if disk_bytes <= 0:
        raise ProviderQuotaError("max_disk_gb_decimal must be positive")
    return ProviderLimits(
        max_requests=max_requests,
        max_response_bytes=min(max_response_bytes, disk_bytes),
        max_total_bytes=min(max_total_bytes, disk_bytes),
        max_total_seconds=max_total_seconds,
        max_concurrency=1,
        timeout_seconds=timeout_seconds,
    )


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff plus Retry-After handling."""

    max_retries: int = 3
    backoff_seconds: tuple[float, ...] = (1.0, 2.0, 4.0)
    max_delay_seconds: float = 60.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ProviderQuotaError("max_retries must be non-negative")
        if not self.backoff_seconds or any(value < 0 for value in self.backoff_seconds):
            raise ProviderQuotaError("backoff_seconds must be non-negative")
        if self.max_delay_seconds < 0:
            raise ProviderQuotaError("max_delay_seconds must be non-negative")

    def delay_seconds(
        self,
        retry_number: int,
        *,
        retry_after_seconds: float | None = None,
        jitter_seconds: float = 0.0,
    ) -> float:
        """Return bounded wait for retry number (0-based) with optional jitter."""

        if retry_number < 0:
            raise ValueError("retry_number must be non-negative")
        if jitter_seconds < 0 or not math.isfinite(jitter_seconds):
            raise ValueError("jitter_seconds must be finite and non-negative")
        if retry_after_seconds is not None and (
            not math.isfinite(retry_after_seconds) or retry_after_seconds < 0
        ):
            raise ValueError("retry_after_seconds must be finite and non-negative")
        index = min(retry_number, len(self.backoff_seconds) - 1)
        wait = max(self.backoff_seconds[index], retry_after_seconds or 0.0) + jitter_seconds
        return min(wait, self.max_delay_seconds)


class ProviderQuotaTracker:
    """Mutable per-run quota ledger for requests, bytes and elapsed time."""

    def __init__(
        self,
        limits: ProviderLimits,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits
        self._monotonic = monotonic
        self.started_at = monotonic()
        self.requests_made = 0
        self.bytes_received = 0
        self.concurrency_in_use = 0

    def elapsed_seconds(self) -> float:
        return max(0.0, self._monotonic() - self.started_at)

    def before_request(self) -> None:
        if self.concurrency_in_use >= self.limits.max_concurrency:
            raise ProviderQuotaError("provider concurrency cap reached")
        if self.requests_made >= self.limits.max_requests:
            raise ProviderQuotaError(
                f"request cap reached (max_requests={self.limits.max_requests})"
            )
        if self.elapsed_seconds() > self.limits.max_total_seconds:
            raise ProviderQuotaError("provider time quota exceeded")
        self.requests_made += 1
        self.concurrency_in_use += 1

    def after_request(self) -> None:
        if self.concurrency_in_use <= 0:
            raise RuntimeError("quota concurrency counter underflow")
        self.concurrency_in_use -= 1
        if self.elapsed_seconds() > self.limits.max_total_seconds:
            raise ProviderQuotaError("provider time quota exceeded")

    def record_bytes(self, byte_count: int) -> None:
        if byte_count < 0:
            raise ProviderQuotaError("byte count must be non-negative")
        if byte_count > self.limits.max_response_bytes:
            raise ProviderQuotaError(
                f"response bytes {byte_count} exceed max_response_bytes="
                f"{self.limits.max_response_bytes}"
            )
        new_total = self.bytes_received + byte_count
        if new_total > self.limits.max_total_bytes:
            raise ProviderQuotaError(
                f"total bytes {new_total} exceed max_total_bytes={self.limits.max_total_bytes}"
            )
        self.bytes_received = new_total


@runtime_checkable
class Provider(Protocol):
    """Provider interface used by CLI and later ingestion milestones."""

    name: str
    synthetic: bool
    config: LoadedConfig

    def capabilities(self) -> CapabilityReport: ...

    def plan(self, *args: Any, **kwargs: Any) -> RequestPlan: ...

    def fetch(self, plan: RequestPlan, **kwargs: Any) -> RawBatch: ...


def canonical_request_hash(
    *,
    provider: str,
    provider_version: str,
    endpoint: str,
    params: Mapping[str, str],
    entitlement_scope: str,
) -> str:
    """SHA-256 over source/version, endpoint, canonical sorted params, scope."""

    from ..provenance import canonical_json_sha256

    return canonical_json_sha256(
        {
            "provider": provider,
            "provider_version": provider_version,
            "endpoint": endpoint,
            "params": {str(key): str(params[key]) for key in sorted(params)},
            "entitlement_scope": entitlement_scope,
        }
    )
