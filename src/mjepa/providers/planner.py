"""Request/pilot planning helpers with explicit caps and no automatic downloads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..config import config_raw
from ..exceptions import ConfigError
from .base import (
    Provider,
    ProviderQuotaError,
    ProviderQuotaTracker,
    RequestPlan,
    provider_limits_from_config,
)
from .theta_v3 import build_theta_v3_plan, config_date_bounds


@dataclass(frozen=True)
class PilotPlan:
    provider: str
    capability: str
    asset: str
    stages: dict[str, tuple[RequestPlan, ...]]
    estimated_requests: int
    estimated_storage_bytes: int
    requires_approval: bool = True
    automatic_download: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "capability": self.capability,
            "asset": self.asset,
            "stages": {
                name: [plan.to_dict() for plan in plans]
                for name, plans in self.stages.items()
            },
            "estimated_requests": self.estimated_requests,
            "estimated_storage_bytes": self.estimated_storage_bytes,
            "requires_approval": self.requires_approval,
            "automatic_download": self.automatic_download,
            "notes": list(self.notes),
        }


def plan_single_request(
    provider: Provider,
    capability: str,
    *,
    asset: str,
    date: str | None = None,
    expiration: str | None = None,
    interval: str | None = None,
    dry_run: bool = True,
) -> RequestPlan:
    """Plan exactly one asset/day/capability request (probe scope)."""

    if provider.name == "theta_v3":
        limits = provider_limits_from_config(provider.config)
        if limits.max_requests < 1:
            raise ProviderQuotaError("max_pilot_requests is zero; probe plan is blocked")
    return provider.plan(
        capability,
        asset=asset,
        date=date,
        expiration=expiration,
        interval=interval,
        dry_run=dry_run,
    )


def build_pilot_plan(
    provider: Provider,
    capability: str,
    *,
    asset: str,
    dates: Sequence[str],
    expiration: str | None = None,
    interval: str | None = None,
    rows_per_session_estimate: int = 1000,
    bytes_per_row_estimate: int = 256,
    max_pilot_sessions: int = 20,
) -> PilotPlan:
    """Build a two-stage (week 1, then 20-session pilot) plan without executing it."""

    if not dates:
        raise ConfigError("pilot plan requires at least one session date")
    if len(dates) > max_pilot_sessions:
        raise ConfigError(
            f"pilot plan cannot exceed {max_pilot_sessions} sessions without new approval"
        )
    if len(set(dates)) != len(dates):
        raise ConfigError("pilot plan dates must be unique")
    if rows_per_session_estimate <= 0 or bytes_per_row_estimate <= 0:
        raise ConfigError("storage estimate constants must be positive")
    raw = config_raw(provider.config)
    limits = raw.get("limits")
    if not isinstance(limits, dict):
        raise ConfigError("validated limits section is missing")
    max_requests = int(limits["max_pilot_requests"])
    if len(dates) > max_requests:
        raise ProviderQuotaError(
            f"pilot plan requests {len(dates)} exceed max_pilot_requests={max_requests}"
        )
    max_disk_bytes = int(float(limits["max_disk_gb_decimal"]) * 1_000_000_000)
    estimated_storage = len(dates) * rows_per_session_estimate * bytes_per_row_estimate
    if estimated_storage > max_disk_bytes:
        raise ProviderQuotaError(
            f"estimated pilot storage {estimated_storage} bytes exceeds disk cap "
            f"{max_disk_bytes} bytes"
        )
    plans: list[RequestPlan] = []
    for session_date in dates:
        plans.append(
            provider.plan(
                capability,
                asset=asset,
                date=session_date,
                expiration=expiration,
                interval=interval,
                dry_run=True,
            )
        )
    first_stage = tuple(plans[:5])
    second_stage = tuple(plans[5:])
    stages: dict[str, tuple[RequestPlan, ...]] = {"week1": first_stage}
    if second_stage:
        stages["pilot20"] = second_stage
    return PilotPlan(
        provider=provider.name,
        capability=capability,
        asset=asset,
        stages=stages,
        estimated_requests=len(plans),
        estimated_storage_bytes=estimated_storage,
        requires_approval=True,
        automatic_download=False,
        notes=(
            "no automatic download beyond the approved pilot cap",
            "stage 1 week first, then explicitly approved 20-session pilot",
        ),
    )


def quota_for_child_tracking(provider: Provider) -> ProviderQuotaTracker:
    """Return a fresh quota tracker based on config limits."""

    return ProviderQuotaTracker(provider_limits_from_config(provider.config))


__all__ = [
    "PilotPlan",
    "build_pilot_plan",
    "build_theta_v3_plan",
    "config_date_bounds",
    "plan_single_request",
    "quota_for_child_tracking",
]
