"""Deterministic local synthetic provider for M01 plan/response tests."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any

from ..config import config_raw
from ..exceptions import ConfigError
from ..provenance import canonical_json_bytes
from ..types import (
    SYNTHETIC_ASSETS,
    SYNTHETIC_RIGHTS_SCOPE,
    SYNTHETIC_SCHEMA_VERSION,
    SYNTHETIC_SOURCE_REVISION,
    SYNTHETIC_START_DATE,
    LoadedConfig,
)
from .base import (
    CapabilityReport,
    CapabilityStatus,
    ProviderResponseError,
    RawBatch,
    RequestPlan,
    canonical_request_hash,
)
from .rights import RightsPolicy
from .theta_v3 import ROUTE_SPECS


class SyntheticProvider:
    """Synthetic fixture provider; local only, no network, deterministic rows."""

    name = "synthetic"
    synthetic = True
    provider_version = SYNTHETIC_SOURCE_REVISION

    def __init__(
        self,
        config: LoadedConfig,
        rights: RightsPolicy | None = None,
        *,
        seed: int = 42,
        mode: str = "signal",
    ) -> None:
        self.config = config
        self.rights = rights
        self.seed = seed
        self.mode = mode

    def capabilities(self) -> CapabilityReport:
        capabilities: dict[str, CapabilityStatus] = {}
        for name, spec in ROUTE_SPECS.items():
            capabilities[name] = CapabilityStatus(
                name=name,
                endpoint=f"synthetic://fixture/{name}",
                status="available",
                reason="deterministic synthetic fixture provider (not real market data)",
                entitlement="synthetic-local",
                synthetic=True,
                schema_version=SYNTHETIC_SCHEMA_VERSION,
                required_rights=(),
                documented_fields=spec.csv_fields,
            )
        return CapabilityReport(
            provider=self.name,
            provider_version=self.provider_version,
            synthetic=True,
            rights_status="SYNTHETIC_LOCAL",
            capabilities=capabilities,
            blocked_reason=None,
            parser_version="synthetic-fixture-v1",
            schema_version=SYNTHETIC_SCHEMA_VERSION,
        )

    def plan(
        self,
        capability: str = "option_quote_history",
        *,
        asset: str | None = None,
        symbol: str | None = None,
        date: str | None = None,
        expiration: str | None = None,
        interval: str | None = None,
        extra_params: Mapping[str, str] | None = None,
        dry_run: bool = True,
    ) -> RequestPlan:
        if capability not in ROUTE_SPECS:
            raise ConfigError(f"unsupported synthetic capability: {capability}")
        selected_asset = symbol if symbol is not None else asset
        if selected_asset is None:
            selected_asset = SYNTHETIC_ASSETS[0]
        if selected_asset not in SYNTHETIC_ASSETS:
            raise ConfigError(
                "synthetic provider only permits SYN_A/SYN_B/SYN_C assets; "
                "real symbols are never used in synthetic records"
            )
        selected_date = date or SYNTHETIC_START_DATE
        parsed_date = _parse_date(selected_date)
        selected_expiration = expiration or (parsed_date + timedelta(days=3)).isoformat()
        parsed_expiration = _parse_date(selected_expiration)
        if parsed_expiration < parsed_date:
            raise ConfigError("expiration must not precede date")
        selected_interval = interval or "5m"
        params: dict[str, str] = {
            "symbol": selected_asset,
            "date": parsed_date.isoformat(),
            "expiration": parsed_expiration.isoformat(),
            "interval": selected_interval,
        }
        if extra_params is not None:
            for key, value in extra_params.items():
                params[str(key)] = str(value)
        endpoint = f"/synthetic/{capability}"
        request_hash = canonical_request_hash(
            provider=self.name,
            provider_version=self.provider_version,
            endpoint=endpoint,
            params=params,
            entitlement_scope=SYNTHETIC_RIGHTS_SCOPE,
        )
        query = "&".join(f"{key}={params[key]}" for key in sorted(params))
        return RequestPlan(
            provider=self.name,
            provider_version=self.provider_version,
            capability=capability,
            method="FIXTURE",
            endpoint=endpoint,
            url=f"synthetic://fixture/{capability}?{query}",
            params=params,
            request_hash=request_hash,
            rights_scope_id=SYNTHETIC_RIGHTS_SCOPE,
            synthetic=True,
            dry_run=dry_run,
            requires_approval=False,
            estimated_requests=1,
            estimated_bytes=1024,
            max_retries=0,
            response_format="synthetic-json",
            notes=(
                "synthetic local fixture only",
                "no network or provider credentials",
            ),
        )

    def fetch(self, plan: RequestPlan, **kwargs: Any) -> RawBatch:
        del kwargs
        if plan.provider != self.name or not plan.synthetic:
            raise ProviderResponseError("plan does not belong to the synthetic provider")
        spec = ROUTE_SPECS.get(plan.capability)
        if spec is None:
            raise ConfigError(f"unsupported synthetic capability: {plan.capability}")
        asset = plan.params.get("symbol", SYNTHETIC_ASSETS[0])
        if asset not in SYNTHETIC_ASSETS:
            raise ProviderResponseError("synthetic batch contains a disallowed asset")
        request_date = _parse_date(plan.params.get("date", SYNTHETIC_START_DATE))
        expiration = _parse_date(
            plan.params.get("expiration", (request_date + timedelta(days=3)).isoformat())
        )
        row = _synthetic_row(plan.capability, asset, request_date, expiration)
        payload = {"fields": list(spec.csv_fields), "rows": [row]}
        byte_count = len(canonical_json_bytes(payload))
        return RawBatch(
            provider=self.name,
            provider_version=self.provider_version,
            schema_version=SYNTHETIC_SCHEMA_VERSION,
            capability=plan.capability,
            request_hash=plan.request_hash,
            rights_scope_id=SYNTHETIC_RIGHTS_SCOPE,
            synthetic=True,
            fields=spec.csv_fields,
            rows=(row,),
            byte_count=byte_count,
            status_code=200,
            latency_ms=0.0,
            parser_version="synthetic-fixture-v1",
        )

    def config_summary(self) -> dict[str, Any]:
        raw = config_raw(self.config)
        return {
            "provider": self.name,
            "mode": raw.get("mode"),
            "seed": self.seed,
            "generator_mode": self.mode,
            "synthetic": True,
        }


def _parse_date(value: str) -> date:
    text = str(value).strip()
    try:
        if len(text) == 8 and text.isdigit():
            return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ConfigError(f"invalid synthetic provider date: {value!r}") from exc


def _synthetic_row(
    capability: str, asset: str, request_date: date, expiration: date
) -> dict[str, Any]:
    timestamp = f"{request_date.isoformat()}T09:35:00"
    expiration_iso = expiration.isoformat()
    if capability == "option_quote_history":
        return {
            "symbol": asset,
            "expiration": expiration_iso,
            "strike": 100.0,
            "right": "CALL",
            "timestamp": timestamp,
            "bid_size": 10,
            "bid_exchange": 1,
            "bid": 1.0,
            "bid_condition": 0,
            "ask_size": 12,
            "ask_exchange": 2,
            "ask": 1.1,
            "ask_condition": 0,
        }
    if capability == "option_greeks_first_order":
        return {
            "symbol": asset,
            "expiration": expiration_iso,
            "strike": 100.0,
            "right": "CALL",
            "timestamp": timestamp,
            "bid": 1.0,
            "ask": 1.1,
            "delta": 0.52,
            "theta": -0.02,
            "vega": 0.1,
            "rho": 0.05,
            "epsilon": 0.0,
            "lambda": 5.0,
            "implied_vol": 0.2,
            "iv_error": 1.0,
            "underlying_timestamp": timestamp,
            "underlying_price": 100.0,
        }
    if capability == "option_open_interest":
        return {
            "symbol": asset,
            "expiration": expiration_iso,
            "strike": 100.0,
            "right": "CALL",
            "timestamp": timestamp,
            "open_interest": 123,
        }
    if capability == "option_trade_history":
        return {
            "symbol": asset,
            "expiration": expiration_iso,
            "strike": 100.0,
            "right": "CALL",
            "timestamp": timestamp,
            "sequence": 1,
            "ext_condition1": 255,
            "ext_condition2": 255,
            "ext_condition3": 255,
            "ext_condition4": 255,
            "condition": 0,
            "size": 1,
            "exchange": 1,
            "price": 1.05,
        }
    if capability == "stock_ohlc":
        return {
            "timestamp": timestamp,
            "open": 100.0,
            "high": 100.5,
            "low": 99.5,
            "close": 100.2,
            "volume": 1000,
            "count": 10,
            "vwap": 100.1,
        }
    if capability == "stock_quote_history":
        return {
            "timestamp": timestamp,
            "bid_size": 10,
            "bid_exchange": 1,
            "bid": 100.0,
            "bid_condition": 0,
            "ask_size": 12,
            "ask_exchange": 2,
            "ask": 100.1,
            "ask_condition": 0,
        }
    if capability == "option_list_expirations":
        return {"symbol": asset, "expiration": expiration_iso}
    if capability == "option_list_strikes":
        return {"symbol": asset, "strike": 100.0}
    raise ConfigError(f"unsupported synthetic capability: {capability}")
