"""Bounded direct-SDK pilot adapter. No client is created or called at import time."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

from ..exceptions import ConfigError
from ..provenance import canonical_json_sha256
from ..types import LoadedConfig
from .base import (
    ProviderQuotaError,
    ProviderQuotaTracker,
    ProviderResponseError,
    ProviderRightsError,
    provider_limits_from_config,
)
from .rights import RightsPolicy

PILOT_ASSETS = frozenset({"SPY", "QQQ", "NVDA"})
PILOT_CAPABILITIES = frozenset({"quote", "greeks_first_order", "open_interest"})
SDK_METHODS = {
    "quote": "option_history_quote",
    "greeks_first_order": "option_history_greeks_first_order",
    "open_interest": "option_history_open_interest",
}


class ThetaSdkClient(Protocol):
    """The relevant methods of the installed ThetaData ThetaClient."""

    def option_history_quote(self, **kwargs: Any) -> Any: ...
    def option_history_greeks_first_order(self, **kwargs: Any) -> Any: ...
    def option_history_open_interest(self, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class SdkPilotRequest:
    asset: str
    session_date: date
    capability: str
    scope_id: str
    request_hash: str


def plan_sdk_pilot(
    *,
    assets: Sequence[str],
    dates: Sequence[date],
    scope_id: str,
    capabilities: Sequence[str] = ("quote", "greeks_first_order", "open_interest"),
    max_requests: int = 100,
) -> tuple[SdkPilotRequest, ...]:
    """Plan a staged subset of the ADR-001 pilot, without I/O or network access."""

    if not scope_id.strip():
        raise ConfigError("pilot rights scope is required")
    if not assets or len(set(assets)) != len(assets) or not set(assets) <= PILOT_ASSETS:
        raise ConfigError("pilot assets must be unique members of SPY/QQQ/NVDA")
    if not dates or len(dates) > 20 or len(set(dates)) != len(dates):
        raise ConfigError("pilot requires 1..20 unique session dates")
    if any(not isinstance(day, date) or isinstance(day, datetime) for day in dates):
        raise ConfigError("pilot dates must be date values")
    if (
        not capabilities
        or len(set(capabilities)) != len(capabilities)
        or not set(capabilities) <= PILOT_CAPABILITIES
    ):
        raise ConfigError("unsupported or duplicate pilot capability")
    count = len(assets) * len(dates) * len(capabilities)
    if count > max_requests:
        raise ProviderQuotaError(f"pilot needs {count} requests; cap is {max_requests}")
    requests: list[SdkPilotRequest] = []
    for day in sorted(dates):
        for asset in sorted(assets):
            for capability in sorted(capabilities):
                descriptor = {
                    "provider": "theta_sdk",
                    "asset": asset,
                    "date": day.isoformat(),
                    "capability": capability,
                    "scope_id": scope_id,
                    "interval": "5m",
                }
                requests.append(
                    SdkPilotRequest(
                        asset, day, capability, scope_id, canonical_json_sha256(descriptor)
                    )
                )
    return tuple(requests)


def _json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ProviderResponseError("SDK timestamp lacks timezone")
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ProviderResponseError("SDK response contains unsupported or non-finite value")


def parse_sdk_frame(frame: Any) -> tuple[dict[str, Any], ...]:
    """Validate a pandas SDK frame without guessing a canonical vendor schema."""

    if not hasattr(frame, "to_dict"):
        raise ProviderResponseError("SDK response must be a pandas DataFrame")
    try:
        records = frame.to_dict(orient="records")
    except (TypeError, ValueError) as exc:
        raise ProviderResponseError("SDK response is not record-oriented") from exc
    if not isinstance(records, list):
        raise ProviderResponseError("SDK response records must be a list")
    rows: list[dict[str, Any]] = []
    for record in records:
        if (
            not isinstance(record, Mapping)
            or not record
            or any(not isinstance(key, str) or not key for key in record)
        ):
            raise ProviderResponseError("SDK response has invalid columns")
        rows.append({key: _json_value(value) for key, value in record.items()})
    return tuple(rows)


class ThetaSdkPilotAdapter:
    """One-request adapter; caller supplies the SDK client only after approval."""

    def __init__(
        self,
        config: LoadedConfig,
        rights: RightsPolicy,
        client: ThetaSdkClient,
        *,
        max_response_bytes: int = 5_000_000,
        max_total_bytes: int = 50_000_000,
        max_total_seconds: float = 30.0,
    ) -> None:
        self.config = config
        self.rights = rights
        self.client = client
        limits = provider_limits_from_config(
            config,
            max_response_bytes=max_response_bytes,
            max_total_bytes=max_total_bytes,
            max_total_seconds=max_total_seconds,
        )
        self.quota = ProviderQuotaTracker(limits)

    def fetch(
        self, request: SdkPilotRequest, *, execution_approval_reference: str | None = None
    ) -> dict[str, Any]:
        if not bool(self.config.raw["limits"]["allow_real_data"]):  # type: ignore[index]
            raise ProviderRightsError("real-data config is disabled")
        if not execution_approval_reference or not execution_approval_reference.strip():
            raise ProviderRightsError("specific execution approval reference is required")
        manifest = self.rights.require("real_data", provider="theta_v3", scope_id=request.scope_id)
        if manifest.provider != "theta_v3":
            raise ProviderRightsError("rights scope belongs to a different provider")
        if not manifest.approval_reference or not manifest.terms_version:
            raise ProviderRightsError(
                "written rights approval and vendor terms version are required"
            )
        if request.asset not in PILOT_ASSETS or request.capability not in PILOT_CAPABILITIES:
            raise ConfigError("request is outside ADR-001 pilot scope")
        expected = plan_sdk_pilot(
            assets=(request.asset,),
            dates=(request.session_date,),
            scope_id=request.scope_id,
            capabilities=(request.capability,),
            max_requests=1,
        )[0]
        if request.request_hash != expected.request_hash:
            raise ConfigError("pilot request hash mismatch")
        self.quota.before_request()
        start = time.monotonic()
        try:
            method = getattr(self.client, SDK_METHODS[request.capability])
            kwargs: dict[str, Any] = {
                "symbol": request.asset,
                "expiration": "*",
                "date": request.session_date,
                "strike": "*",
                "right": "both",
            }
            if request.capability != "open_interest":
                kwargs["interval"] = "5m"
            frame = method(**kwargs)
            rows = parse_sdk_frame(frame)
        except ProviderResponseError:
            raise
        except Exception as exc:
            # SDK exceptions can contain credentials or raw provider payloads.
            raise ProviderResponseError(f"SDK request failed ({type(exc).__name__})") from None
        finally:
            self.quota.after_request()
        from ..provenance import canonical_json_bytes

        byte_count = len(canonical_json_bytes(rows))
        self.quota.record_bytes(byte_count)
        return {
            "provider": "theta_sdk",
            "request_hash": request.request_hash,
            "rights_scope_id": request.scope_id,
            "rows": rows,
            "row_count": len(rows),
            "byte_count": byte_count,
            "latency_ms": round((time.monotonic() - start) * 1000, 3),
            "synthetic": False,
            "source": "ThetaData SDK option history",
            "canonical": False,
            "stored": False,
        }
