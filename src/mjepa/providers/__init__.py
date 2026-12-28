"""Provider factory and public interfaces for M01."""

from __future__ import annotations

from typing import Any

from ..types import LoadedConfig
from .base import (
    CapabilityReport,
    CapabilityStatus,
    HttpResponse,
    Provider,
    ProviderEntitlementError,
    ProviderError,
    ProviderHttpError,
    ProviderLimits,
    ProviderQuotaError,
    ProviderQuotaTracker,
    ProviderResponseError,
    ProviderRetryExhaustedError,
    ProviderRightsError,
    ProviderUnavailableError,
    RawBatch,
    RequestPlan,
    RetryPolicy,
    Transport,
    UnsupportedCapabilityError,
    UnsupportedProviderError,
    canonical_request_hash,
    provider_limits_from_config,
)
from .planner import PilotPlan, build_pilot_plan, plan_single_request
from .rights import (
    PERMISSION_FLAGS,
    DeletionPlan,
    RightsManifest,
    RightsPolicy,
    apply_deletion_plan,
    intersect_permissions,
    plan_deletion_dry_run,
)
from .synthetic import SyntheticProvider
from .theta_sdk import SdkPilotRequest, ThetaSdkPilotAdapter, plan_sdk_pilot
from .theta_v3 import (
    DEFAULT_BASE_URL,
    ROUTE_SPECS,
    LoopbackHttpTransport,
    ThetaV3Provider,
    build_theta_v3_plan,
    build_theta_v3_url,
    execute_with_retries,
    is_retryable_status,
    parse_csv_response,
    parse_retry_after,
    parse_theta_v3_csv,
    summarize_raw_batch,
    validate_loopback_base_url,
)

PROVIDER_NAMES = frozenset({"synthetic", "theta_v3"})


def create_provider(
    name: str | LoadedConfig = "synthetic",
    *,
    config: LoadedConfig | None = None,
    rights: RightsPolicy | None = None,
    **kwargs: Any,
) -> Provider:
    """Provider factory; defaults to the local synthetic provider.

    Accepts ``create_provider(name, config=...)`` or ``create_provider(config)``.
    """

    if isinstance(name, LoadedConfig):
        if config is not None:
            raise UnsupportedProviderError("config supplied twice to create_provider")
        config = name
        name = "synthetic"
    if config is None:
        raise UnsupportedProviderError("config is required to create a provider")
    normalized = name.strip().lower()
    if normalized == "synthetic":
        return SyntheticProvider(config, rights, **kwargs)
    if normalized in {"theta_v3", "theta"}:
        return ThetaV3Provider(config, rights, **kwargs)
    raise UnsupportedProviderError(f"unknown provider: {name!r}")


__all__ = [
    "DEFAULT_BASE_URL",
    "PERMISSION_FLAGS",
    "PROVIDER_NAMES",
    "ROUTE_SPECS",
    "CapabilityReport",
    "CapabilityStatus",
    "DeletionPlan",
    "HttpResponse",
    "LoopbackHttpTransport",
    "PilotPlan",
    "Provider",
    "ProviderEntitlementError",
    "ProviderError",
    "ProviderHttpError",
    "ProviderLimits",
    "ProviderQuotaError",
    "ProviderQuotaTracker",
    "ProviderResponseError",
    "ProviderRetryExhaustedError",
    "ProviderRightsError",
    "ProviderUnavailableError",
    "RawBatch",
    "RequestPlan",
    "RetryPolicy",
    "RightsManifest",
    "RightsPolicy",
    "SyntheticProvider",
    "SdkPilotRequest",
    "ThetaSdkPilotAdapter",
    "ThetaV3Provider",
    "Transport",
    "UnsupportedCapabilityError",
    "UnsupportedProviderError",
    "apply_deletion_plan",
    "build_pilot_plan",
    "build_theta_v3_plan",
    "build_theta_v3_url",
    "canonical_request_hash",
    "create_provider",
    "execute_with_retries",
    "intersect_permissions",
    "is_retryable_status",
    "parse_csv_response",
    "parse_retry_after",
    "parse_theta_v3_csv",
    "plan_deletion_dry_run",
    "plan_single_request",
    "plan_sdk_pilot",
    "provider_limits_from_config",
    "summarize_raw_batch",
    "validate_loopback_base_url",
]
