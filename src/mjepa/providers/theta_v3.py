"""Plan-only Theta Terminal v3 URL builder, strict CSV parser and guarded probe."""

from __future__ import annotations

import csv
import importlib
import io
import math
import re
import string
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from ..config import config_raw, ensure_permission
from ..exceptions import ConfigError, RightsError
from ..types import LoadedConfig
from .base import (
    CapabilityReport,
    CapabilityStatus,
    HttpResponse,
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
    canonical_request_hash,
    provider_limits_from_config,
)
from .rights import RightsPolicy

PROVIDER_NAME = "theta_v3"
PROVIDER_VERSION = "v3"
PARSER_VERSION = "theta_v3-csv-1.0.0"
SCHEMA_VERSION = "theta_v3-csv-1.0"
DEFAULT_BASE_URL = "http://127.0.0.1:25503"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MIN_DATE = date(2024, 1, 1)
MAX_DATE = date(2025, 12, 31)
ALLOWED_INTERVALS = frozenset(
    {
        "tick",
        "10ms",
        "100ms",
        "500ms",
        "1s",
        "5s",
        "10s",
        "15s",
        "30s",
        "1m",
        "5m",
        "10m",
        "15m",
        "30m",
        "1h",
    }
)
SUB_MINUTE_INTERVALS = frozenset(
    {"tick", "10ms", "100ms", "500ms", "1s", "5s", "10s", "15s", "30s"}
)
ALLOWED_RIGHTS_VALUES = frozenset({"call", "put", "both"})
ALLOWED_RATE_TYPES = frozenset(
    {
        "sofr",
        "treasury_m1",
        "treasury_m3",
        "treasury_m6",
        "treasury_y1",
        "treasury_y2",
        "treasury_y3",
        "treasury_y5",
        "treasury_y7",
        "treasury_y10",
        "treasury_y20",
        "treasury_y30",
    }
)
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
SECRET_PARAM_NAMES = frozenset(
    {
        "token",
        "api_key",
        "apikey",
        "key",
        "secret",
        "password",
        "passwd",
        "auth",
        "authorization",
        "credential",
        "credentials",
    }
)
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z?$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DATE_COMPACT_RE = re.compile(r"^\d{8}$")
TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?$")
SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
INT_RE = re.compile(r"^[+-]?\d+$")
FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
BASE_URL_RE = re.compile(r"^(https?)://(\[[0-9A-Fa-f:]+\]|[A-Za-z0-9.\-]+)(?::(\d+))?$")
URL_RE = re.compile(r"^(https?)://([^/?#]+)(/\S*)$")


@dataclass(frozen=True)
class RouteSpec:
    capability: str
    endpoint: str
    entitlement: str
    required_params: tuple[str, ...]
    optional_params: tuple[str, ...]
    csv_fields: tuple[str, ...]
    requires_interval: bool = False
    allows_wildcard_expiration: bool = False
    allows_date: bool = True
    allows_expiration: bool = True

    @property
    def allowed_params(self) -> frozenset[str]:
        return frozenset(self.required_params) | frozenset(self.optional_params)


ROUTE_SPECS: dict[str, RouteSpec] = {
    "option_quote_history": RouteSpec(
        capability="option_quote_history",
        endpoint="/v3/option/history/quote",
        entitlement="options",
        required_params=("symbol", "expiration", "date"),
        optional_params=(
            "interval",
            "strike",
            "right",
            "max_dte",
            "strike_range",
            "start_time",
            "end_time",
            "format",
        ),
        csv_fields=(
            "symbol",
            "expiration",
            "strike",
            "right",
            "timestamp",
            "bid_size",
            "bid_exchange",
            "bid",
            "bid_condition",
            "ask_size",
            "ask_exchange",
            "ask",
            "ask_condition",
        ),
        requires_interval=True,
        allows_wildcard_expiration=True,
    ),
    "option_greeks_first_order": RouteSpec(
        capability="option_greeks_first_order",
        endpoint="/v3/option/history/greeks/first_order",
        entitlement="options",
        required_params=("symbol", "expiration", "date"),
        optional_params=(
            "interval",
            "strike",
            "right",
            "max_dte",
            "strike_range",
            "start_time",
            "end_time",
            "annual_dividend",
            "annual_dividend_amount",
            "rate_type",
            "rate_value",
            "version",
            "format",
        ),
        csv_fields=(
            "symbol",
            "expiration",
            "strike",
            "right",
            "timestamp",
            "bid",
            "ask",
            "delta",
            "theta",
            "vega",
            "rho",
            "epsilon",
            "lambda",
            "implied_vol",
            "iv_error",
            "underlying_timestamp",
            "underlying_price",
        ),
        requires_interval=True,
        allows_wildcard_expiration=True,
    ),
    "option_open_interest": RouteSpec(
        capability="option_open_interest",
        endpoint="/v3/option/history/open_interest",
        entitlement="options",
        required_params=("symbol", "expiration", "date"),
        optional_params=(
            "strike",
            "right",
            "max_dte",
            "strike_range",
            "format",
        ),
        csv_fields=(
            "symbol",
            "expiration",
            "strike",
            "right",
            "timestamp",
            "open_interest",
        ),
        allows_wildcard_expiration=True,
    ),
    "option_trade_history": RouteSpec(
        capability="option_trade_history",
        endpoint="/v3/option/history/trade",
        entitlement="options",
        required_params=("symbol", "expiration", "date"),
        optional_params=(
            "strike",
            "right",
            "max_dte",
            "strike_range",
            "start_time",
            "end_time",
            "format",
        ),
        csv_fields=(
            "symbol",
            "expiration",
            "strike",
            "right",
            "timestamp",
            "sequence",
            "ext_condition1",
            "ext_condition2",
            "ext_condition3",
            "ext_condition4",
            "condition",
            "size",
            "exchange",
            "price",
        ),
        allows_wildcard_expiration=True,
    ),
    "stock_ohlc": RouteSpec(
        capability="stock_ohlc",
        endpoint="/v3/stock/history/ohlc",
        entitlement="stock",
        required_params=("symbol", "date"),
        optional_params=(
            "interval",
            "start_time",
            "end_time",
            "venue",
            "format",
        ),
        csv_fields=("timestamp", "open", "high", "low", "close", "volume", "count", "vwap"),
        requires_interval=True,
        allows_expiration=False,
    ),
    "stock_quote_history": RouteSpec(
        capability="stock_quote_history",
        endpoint="/v3/stock/history/quote",
        entitlement="stock",
        required_params=("symbol", "date"),
        optional_params=(
            "interval",
            "start_time",
            "end_time",
            "venue",
            "format",
        ),
        csv_fields=(
            "timestamp",
            "bid_size",
            "bid_exchange",
            "bid",
            "bid_condition",
            "ask_size",
            "ask_exchange",
            "ask",
            "ask_condition",
        ),
        requires_interval=True,
        allows_expiration=False,
    ),
    "option_list_expirations": RouteSpec(
        capability="option_list_expirations",
        endpoint="/v3/option/list/expirations",
        entitlement="options",
        required_params=("symbol",),
        optional_params=("format",),
        csv_fields=("symbol", "expiration"),
        allows_date=False,
        allows_expiration=False,
    ),
    "option_list_strikes": RouteSpec(
        capability="option_list_strikes",
        endpoint="/v3/option/list/strikes",
        entitlement="options",
        required_params=("symbol", "expiration"),
        optional_params=("format",),
        csv_fields=("symbol", "strike"),
        allows_date=False,
        allows_expiration=True,
        allows_wildcard_expiration=False,
    ),
}

INT_FIELDS = frozenset(
    {
        "bid_size",
        "bid_exchange",
        "bid_condition",
        "ask_size",
        "ask_exchange",
        "ask_condition",
        "volume",
        "count",
        "open_interest",
        "sequence",
        "ext_condition1",
        "ext_condition2",
        "ext_condition3",
        "ext_condition4",
        "condition",
        "size",
        "exchange",
    }
)
FLOAT_FIELDS = frozenset(
    {
        "strike",
        "bid",
        "ask",
        "open",
        "high",
        "low",
        "close",
        "vwap",
        "delta",
        "theta",
        "vega",
        "rho",
        "epsilon",
        "lambda",
        "implied_vol",
        "iv_error",
        "underlying_price",
        "price",
    }
)
TIMESTAMP_FIELDS = frozenset({"timestamp", "underlying_timestamp"})
DATE_FIELDS = frozenset({"expiration"})


def config_date_bounds(config: LoadedConfig | Mapping[str, Any]) -> tuple[date, date]:
    """Use pre-registered fold ranges as plan date bounds (inclusive)."""

    raw = config_raw(config)
    evaluation = raw.get("evaluation")
    if not isinstance(evaluation, Mapping):
        return MIN_DATE, MAX_DATE
    folds = evaluation.get("folds")
    if not isinstance(folds, list) or not folds:
        return MIN_DATE, MAX_DATE
    starts: list[date] = []
    ends: list[date] = []
    for fold in folds:
        if not isinstance(fold, Mapping):
            continue
        for key in ("train", "validation", "calibration", "evaluation"):
            value = fold.get(key)
            if isinstance(value, list) and len(value) == 2:
                try:
                    starts.append(date.fromisoformat(str(value[0])))
                    ends.append(
                        date.fromisoformat(str(value[1])) - timedelta(days=1)
                    )
                except ValueError:
                    continue
    if not starts or not ends:
        return MIN_DATE, MAX_DATE
    return min(starts), max(ends)


def validate_loopback_base_url(base_url: str) -> str:
    """Validate and normalize a loopback-only base URL with no credentials/path."""

    if not isinstance(base_url, str) or not base_url.strip():
        raise ConfigError("theta_v3 base_url must be non-empty")
    value = base_url.strip().rstrip("/")
    match = BASE_URL_RE.fullmatch(value)
    if match is None:
        raise ConfigError("theta_v3 base_url must be scheme://loopback-host[:port] with no path")
    scheme, host_token, port_token = match.groups()
    host = host_token.strip("[]").lower()
    if host not in LOOPBACK_HOSTS:
        raise ConfigError("theta_v3 base_url must target a loopback host")
    if port_token is not None:
        port = int(port_token)
        if port < 1 or port > 65535:
            raise ConfigError("theta_v3 base_url port is out of range")
    if scheme not in {"http", "https"}:
        raise ConfigError("theta_v3 base_url scheme must be http or https")
    return f"{scheme}://{host_token}" + (f":{port_token}" if port_token else "")


def _validate_loopback_url(url: str) -> None:
    match = URL_RE.fullmatch(url)
    if match is None:
        raise ProviderRightsError("request URL is not a valid loopback URL")
    scheme, netloc, path = match.groups()
    host_port = netloc.rsplit("@", 1)[-1]
    if "@" in netloc:
        raise ProviderRightsError("request URL must not contain credentials")
    host = host_port.split(":", 1)[0].strip("[]").lower()
    if host not in LOOPBACK_HOSTS or scheme not in {"http", "https"}:
        raise ProviderRightsError("request URL must target a loopback host")
    if not path.startswith("/v3/"):
        raise ProviderRightsError("request URL path must be a Theta v3 route")


def _quote_component(value: str) -> str:
    safe = set(string.ascii_letters + string.digits + "-._~*")
    pieces: list[str] = []
    for char in value:
        if char in safe:
            pieces.append(char)
        else:
            pieces.extend(f"%{byte:02X}" for byte in char.encode("utf-8"))
    return "".join(pieces)


def build_theta_v3_url(base_url: str, endpoint: str, params: Mapping[str, str]) -> str:
    """Build a canonical sorted-query loopback URL with no secret parameters."""

    normalized_base = validate_loopback_base_url(base_url)
    if not endpoint.startswith("/v3/"):
        raise ConfigError("theta_v3 endpoint must start with /v3/")
    if "?" in endpoint or "#" in endpoint:
        raise ConfigError("theta_v3 endpoint must not contain query/fragment")
    for key in params:
        if str(key).lower() in SECRET_PARAM_NAMES:
            raise ConfigError(f"secret-like query parameter is forbidden: {key}")
    query_parts = [
        f"{_quote_component(str(key))}={_quote_component(str(params[key]))}"
        for key in sorted(params)
    ]
    query = "&".join(query_parts)
    return normalized_base + endpoint + (f"?{query}" if query else "")


def _parse_date_param(value: str, name: str) -> date:
    text = str(value).strip()
    try:
        if DATE_COMPACT_RE.fullmatch(text):
            return datetime.strptime(text, "%Y%m%d").date()
        if DATE_RE.fullmatch(text):
            return date.fromisoformat(text)
    except ValueError as exc:
        raise ConfigError(f"invalid {name} date: {value!r}") from exc
    raise ConfigError(f"invalid {name} date format: {value!r}")


def _format_date_param(value: date) -> str:
    return value.strftime("%Y%m%d")


def _normalize_symbol(value: str) -> str:
    symbol = str(value).strip().upper()
    if not SYMBOL_RE.fullmatch(symbol):
        raise ConfigError(f"invalid symbol: {value!r}")
    return symbol


def _validate_common_param(key: str, value: str) -> str:
    text = str(value).strip()
    if key in {"start_time", "end_time"}:
        if not TIME_RE.fullmatch(text):
            raise ConfigError(f"invalid {key}: {value!r}")
        return text
    if key == "right":
        right = text.lower()
        if right not in ALLOWED_RIGHTS_VALUES:
            raise ConfigError(f"invalid right filter: {value!r}")
        return right
    if key == "venue":
        venue = text.lower()
        if venue not in {"nqb", "utp_cta"}:
            raise ConfigError(f"invalid venue: {value!r}")
        return venue
    if key == "rate_type":
        rate_type = text.lower()
        if rate_type not in ALLOWED_RATE_TYPES:
            raise ConfigError(f"invalid rate_type: {value!r}")
        return rate_type
    if key == "version":
        if text not in {"latest", "1"}:
            raise ConfigError(f"invalid greeks version: {value!r}")
        return text
    if key == "strike":
        if text == "*":
            return text
        if not FLOAT_RE.fullmatch(text):
            raise ConfigError(f"invalid strike: {value!r}")
        number = float(text)
        if not math.isfinite(number) or number <= 0:
            raise ConfigError(f"strike must be finite and positive: {value!r}")
        return text
    if key in {"max_dte", "strike_range"}:
        if not INT_RE.fullmatch(text):
            raise ConfigError(f"invalid integer {key}: {value!r}")
        number = int(text)
        if number < 0:
            raise ConfigError(f"{key} must be non-negative")
        return str(number)
    if key in {
        "annual_dividend",
        "annual_dividend_amount",
        "rate_value",
    }:
        if not FLOAT_RE.fullmatch(text):
            raise ConfigError(f"invalid numeric {key}: {value!r}")
        number = float(text)
        if not math.isfinite(number) or number < 0:
            raise ConfigError(f"{key} must be finite and non-negative")
        return text
    if key == "format":
        if text.lower() != "csv":
            raise ConfigError("only reviewed CSV response format is supported")
        return "csv"
    return text


def _validate_plan_params(
    spec: RouteSpec,
    raw_params: Mapping[str, str],
    *,
    min_date: date,
    max_date: date,
) -> dict[str, str]:
    for key in raw_params:
        if str(key).lower() in SECRET_PARAM_NAMES:
            raise ConfigError(f"secret-like query parameter is forbidden: {key}")
    unknown = set(raw_params) - spec.allowed_params
    if unknown:
        raise ConfigError(
            f"unsupported parameter(s) for {spec.capability}: {', '.join(sorted(unknown))}"
        )
    params = {key: str(value).strip() for key, value in raw_params.items() if value is not None}
    if spec.requires_interval and "interval" not in params:
        params["interval"] = "5m"
    for required in spec.required_params:
        if required not in params or not params[required]:
            raise ConfigError(f"missing required parameter {required} for {spec.capability}")

    if "symbol" in params:
        params["symbol"] = _normalize_symbol(params["symbol"])

    parsed_date: date | None = None
    if "date" in params:
        parsed_date = _parse_date_param(params["date"], "date")
        if parsed_date < min_date or parsed_date > max_date:
            raise ConfigError(
                f"date {parsed_date.isoformat()} outside bounds "
                f"[{min_date.isoformat()}, {max_date.isoformat()}]"
            )
        params["date"] = _format_date_param(parsed_date)

    if "expiration" in params:
        expiration_text = params["expiration"]
        if expiration_text == "*":
            if not spec.allows_wildcard_expiration:
                raise ConfigError(f"wildcard expiration is not supported for {spec.capability}")
            if parsed_date is None:
                raise ConfigError("wildcard expiration requires a single date")
            interval = params.get("interval")
            if interval is None or interval in SUB_MINUTE_INTERVALS:
                raise ConfigError(
                    "wildcard expiration requires interval of at least 1m on one day"
                )
        else:
            expiration_date = _parse_date_param(expiration_text, "expiration")
            if expiration_date < min_date or expiration_date > max_date:
                raise ConfigError(
                    f"expiration {expiration_date.isoformat()} outside bounds "
                    f"[{min_date.isoformat()}, {max_date.isoformat()}]"
                )
            if parsed_date is not None and expiration_date < parsed_date:
                raise ConfigError("expiration must not precede request date")
            params["expiration"] = _format_date_param(expiration_date)

    if "interval" in params:
        interval = params["interval"].lower()
        if interval not in ALLOWED_INTERVALS:
            raise ConfigError(f"unsupported interval: {params['interval']!r}")
        params["interval"] = interval

    for key in list(params):
        if key in {"symbol", "date", "expiration", "interval"}:
            continue
        params[key] = _validate_common_param(key, params[key])
    return params


def build_theta_v3_plan(
    *,
    capability: str,
    date: str | None = None,
    asset: str | None = None,
    symbol: str | None = None,
    expiration: str | None = None,
    interval: str | None = None,
    extra_params: Mapping[str, str] | None = None,
    rights_scope_id: str = "BLOCKED_REAL_DATA",
    base_url: str = DEFAULT_BASE_URL,
    min_date: date = MIN_DATE,
    max_date: date = MAX_DATE,
    dry_run: bool = True,
    max_retries: int = 3,
    estimated_bytes: int = 0,
) -> RequestPlan:
    """Plan one Theta Terminal v3 request; never performs I/O or contains secrets."""

    spec = ROUTE_SPECS.get(capability)
    if spec is None:
        raise ConfigError(f"unsupported theta_v3 capability: {capability}")
    if asset is not None and symbol is not None and asset.strip().upper() != symbol.strip().upper():
        raise ConfigError("asset and symbol must match when both are supplied")
    chosen_symbol = symbol if symbol is not None else asset
    raw_params: dict[str, str] = {}
    if chosen_symbol is not None:
        raw_params["symbol"] = chosen_symbol
    if date is not None:
        raw_params["date"] = date
    if expiration is not None:
        raw_params["expiration"] = expiration
    if interval is not None:
        raw_params["interval"] = interval
    if extra_params is not None:
        for key, value in extra_params.items():
            if key in raw_params and raw_params[key] != str(value):
                raise ConfigError(f"conflicting parameter supplied twice: {key}")
            raw_params[key] = str(value)
    params = _validate_plan_params(spec, raw_params, min_date=min_date, max_date=max_date)
    validated_base = validate_loopback_base_url(base_url)
    url = build_theta_v3_url(validated_base, spec.endpoint, params)
    normalized_scope = rights_scope_id.strip() if rights_scope_id else "BLOCKED_REAL_DATA"
    request_hash = canonical_request_hash(
        provider=PROVIDER_NAME,
        provider_version=PROVIDER_VERSION,
        endpoint=spec.endpoint,
        params=params,
        entitlement_scope=normalized_scope,
    )
    return RequestPlan(
        provider=PROVIDER_NAME,
        provider_version=PROVIDER_VERSION,
        capability=capability,
        method="GET",
        endpoint=spec.endpoint,
        url=url,
        params=params,
        request_hash=request_hash,
        rights_scope_id=normalized_scope,
        synthetic=False,
        dry_run=dry_run,
        requires_approval=True,
        estimated_requests=1,
        estimated_bytes=estimated_bytes,
        max_retries=max_retries,
        response_format="csv",
        notes=(
            "plan-only; loopback host enforced",
            "no credentials or secret query parameters permitted",
        ),
    )


def _header_lookup(headers: Mapping[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    target = name.lower()
    for key, value in headers.items():
        if str(key).lower() == target:
            return str(value)
    return None


def validate_response_headers(headers: Mapping[str, str] | None) -> str:
    """Validate mock/provider headers and return pinned schema version."""

    content_type = _header_lookup(headers, "content-type")
    if content_type is not None:
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type not in {"text/csv", "application/csv"}:
            raise ProviderResponseError(f"unsupported response content-type: {media_type!r}")
    version = _header_lookup(headers, "x-theta-terminal-version") or _header_lookup(
        headers, "x-provider-version"
    )
    if version is not None:
        normalized = version.strip().lower()
        if not (normalized == "3" or normalized.startswith("v3") or normalized.startswith("3.")):
            raise ProviderResponseError(f"unsupported Theta Terminal version: {version!r}")
    return SCHEMA_VERSION


def _parse_timestamp(value: str, *, field: str, row_number: int) -> str:
    if not TIMESTAMP_RE.fullmatch(value):
        raise ProviderResponseError(
            f"invalid timestamp in {field} at row {row_number}"
        )
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ProviderResponseError(
            f"invalid timestamp in {field} at row {row_number}"
        ) from exc
    return value


def _parse_expiration(value: str, *, row_number: int) -> str:
    if not DATE_RE.fullmatch(value):
        raise ProviderResponseError(f"invalid expiration at row {row_number}")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ProviderResponseError(f"invalid expiration at row {row_number}") from exc
    return value


def _parse_field(field: str, value: str, *, row_number: int) -> Any:
    if field in INT_FIELDS:
        if not INT_RE.fullmatch(value):
            raise ProviderResponseError(f"invalid integer {field} at row {row_number}")
        parsed_int = int(value)
        if parsed_int < 0:
            raise ProviderResponseError(f"negative integer {field} at row {row_number}")
        return parsed_int
    if field in FLOAT_FIELDS:
        if not FLOAT_RE.fullmatch(value):
            raise ProviderResponseError(f"invalid number {field} at row {row_number}")
        parsed_float = float(value)
        if not math.isfinite(parsed_float):
            raise ProviderResponseError(f"non-finite number {field} at row {row_number}")
        if field == "strike" and parsed_float <= 0:
            raise ProviderResponseError(f"strike must be positive at row {row_number}")
        if field not in {"delta", "theta", "vega", "rho", "epsilon", "lambda", "strike"}:
            if parsed_float < 0:
                raise ProviderResponseError(f"negative number {field} at row {row_number}")
        return parsed_float
    if field in TIMESTAMP_FIELDS:
        return _parse_timestamp(value, field=field, row_number=row_number)
    if field in DATE_FIELDS:
        return _parse_expiration(value, row_number=row_number)
    if field == "right":
        if value.upper() not in {"C", "P", "CALL", "PUT"}:
            raise ProviderResponseError(f"invalid right at row {row_number}")
        return value
    if field == "symbol":
        if not value or not SYMBOL_RE.fullmatch(value.upper()):
            raise ProviderResponseError(f"invalid symbol at row {row_number}")
        return value
    if not value:
        raise ProviderResponseError(f"empty field {field} at row {row_number}")
    return value


def parse_theta_v3_csv(
    capability: str,
    content: str | bytes,
    *,
    headers: Mapping[str, str] | None = None,
    max_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Strictly parse reviewed Theta v3 CSV fields into typed raw rows."""

    spec = ROUTE_SPECS.get(capability)
    if spec is None:
        raise ConfigError(f"unsupported theta_v3 capability: {capability}")
    if isinstance(content, bytes):
        if max_bytes is not None and len(content) > max_bytes:
            raise ProviderQuotaError(
                f"response bytes {len(content)} exceed max_response_bytes={max_bytes}"
            )
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ProviderResponseError("response is not valid UTF-8 CSV") from exc
    else:
        text = content
        if max_bytes is not None and len(text.encode("utf-8")) > max_bytes:
            raise ProviderQuotaError(
                f"response bytes exceed max_response_bytes={max_bytes}"
            )
    if "\x00" in text:
        raise ProviderResponseError("response contains NUL byte")
    validate_response_headers(headers)
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise ProviderResponseError("empty CSV response (missing header)") from exc
    if tuple(header) != spec.csv_fields:
        raise ProviderResponseError(
            f"CSV header mismatch for {capability}: expected reviewed fields "
            f"{list(spec.csv_fields)}"
        )
    rows: list[dict[str, Any]] = []
    for row_number, raw_row in enumerate(reader, start=2):
        if not raw_row:
            continue
        if len(raw_row) != len(spec.csv_fields):
            raise ProviderResponseError(
                f"CSV column count mismatch at row {row_number} for {capability}"
            )
        row: dict[str, Any] = {}
        for field, raw_value in zip(spec.csv_fields, raw_row, strict=True):
            value = raw_value.strip()
            row[field] = _parse_field(field, value, row_number=row_number)
        if capability == "stock_ohlc":
            if row["high"] < row["low"]:
                raise ProviderResponseError(f"OHLC high < low at row {row_number}")
            if row["open"] <= 0 or row["high"] <= 0 or row["low"] <= 0 or row["close"] <= 0:
                raise ProviderResponseError(f"OHLC price must be positive at row {row_number}")
        rows.append(row)
    return rows


def parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    if FLOAT_RE.fullmatch(text):
        number = float(text)
        if math.isfinite(number) and number >= 0:
            return number
        return None
    try:
        from email.utils import parsedate_to_datetime

        parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        delay = (parsed.astimezone(UTC) - datetime.now(UTC)).total_seconds()
        return max(0.0, delay)
    except (TypeError, ValueError):
        return None


def is_retryable_status(status_code: int) -> bool:
    return status_code in RETRYABLE_STATUS_CODES or 500 <= status_code < 600


def execute_with_retries(
    plan: RequestPlan,
    transport: Transport,
    *,
    policy: RetryPolicy,
    quota: ProviderQuotaTracker,
    sleep: Callable[[float], None] = time.sleep,
    jitter_seconds: float = 0.0,
) -> HttpResponse:
    """Execute a loopback plan with bounded retries, quotas and 429 handling."""

    _validate_loopback_url(plan.url)
    max_retries = min(policy.max_retries, plan.max_retries)
    if max_retries < 0:
        raise ProviderError("max_retries must be non-negative")
    attempt = 0
    while True:
        quota.before_request()
        response: HttpResponse | None = None
        transport_error: BaseException | None = None
        try:
            try:
                response = transport.request(
                    plan.method,
                    plan.url,
                    timeout_seconds=quota.limits.timeout_seconds,
                    max_bytes=quota.limits.max_response_bytes,
                )
            except (ProviderUnavailableError, TimeoutError, OSError) as exc:
                transport_error = exc
            if response is not None:
                quota.record_bytes(len(response.body))
        finally:
            quota.after_request()
        if transport_error is not None:
            if attempt >= max_retries:
                raise ProviderRetryExhaustedError(
                    "provider transport failed after retry cap"
                ) from transport_error
            wait = policy.delay_seconds(
                attempt, retry_after_seconds=None, jitter_seconds=jitter_seconds
            )
            if wait > 0:
                sleep(wait)
            attempt += 1
            continue
        assert response is not None
        status_code = response.status_code
        if 200 <= status_code < 300:
            return response
        if status_code in {401, 403}:
            raise ProviderEntitlementError(
                f"provider entitlement/rights rejected request (status {status_code})"
            )
        if is_retryable_status(status_code):
            retry_after = parse_retry_after(_header_lookup(response.headers, "retry-after"))
            if attempt >= max_retries:
                raise ProviderRetryExhaustedError(
                    f"provider retry cap exceeded (status {status_code})",
                    status_code=status_code,
                )
            wait = policy.delay_seconds(
                attempt,
                retry_after_seconds=retry_after,
                jitter_seconds=jitter_seconds,
            )
            if wait > 0:
                sleep(wait)
            attempt += 1
            continue
        raise ProviderHttpError(
            f"provider HTTP error status={status_code}", status_code=status_code
        )


class LoopbackHttpTransport:
    """Explicit loopback HTTP transport; only used after execute authorization."""

    def request(
        self,
        method: str,
        url: str,
        *,
        timeout_seconds: float,
        max_bytes: int,
    ) -> HttpResponse:
        if method.upper() != "GET":
            raise ProviderError("only GET is supported for Theta v3 history endpoints")
        _validate_loopback_url(url)
        if max_bytes <= 0:
            raise ProviderQuotaError("max_bytes must be positive")
        started = time.monotonic()
        request_module = importlib.import_module("urllib.request")
        error_module = importlib.import_module("urllib.error")
        request = request_module.Request(url, method="GET", headers={"Accept": "text/csv"})
        try:
            with request_module.urlopen(request, timeout=timeout_seconds) as response:
                status = int(getattr(response, "status", 200))
                headers = {str(k): str(v) for k, v in response.headers.items()}
                body = response.read(max_bytes + 1)
        except error_module.HTTPError as exc:
            status = int(exc.code)
            headers = (
                {str(k): str(v) for k, v in exc.headers.items()}
                if exc.headers is not None
                else {}
            )
            body = exc.read(max_bytes + 1)
        except (TimeoutError, OSError) as exc:
            raise ProviderUnavailableError(f"loopback terminal unreachable: {exc}") from exc
        if len(body) > max_bytes:
            raise ProviderQuotaError(
                f"response exceeds max_response_bytes={max_bytes}"
            )
        latency_ms = (time.monotonic() - started) * 1000.0
        return HttpResponse(
            status_code=status,
            body=bytes(body),
            headers=headers,
            latency_ms=latency_ms,
        )


def summarize_raw_batch(batch: RawBatch) -> dict[str, Any]:
    """Build a sanitized probe summary without raw rows or licensed values."""

    rows = batch.rows
    timestamp_values: list[str] = []
    for row in rows:
        timestamp = row.get("timestamp")
        if isinstance(timestamp, str):
            timestamp_values.append(timestamp)
    distinct_instruments = {
        str(row.get("symbol"))
        for row in rows
        if row.get("symbol") is not None
    }
    summary: dict[str, Any] = {
        "provider": batch.provider,
        "provider_version": batch.provider_version,
        "synthetic": batch.synthetic,
        "capability": batch.capability,
        "schema_version": batch.schema_version,
        "parser_version": batch.parser_version,
        "request_hash": batch.request_hash,
        "rights_scope_id": batch.rights_scope_id,
        "row_count": batch.row_count,
        "byte_count": batch.byte_count,
        "status_code": batch.status_code,
        "latency_ms": batch.latency_ms,
        "field_count": len(batch.fields),
        "timestamp_min": min(timestamp_values) if timestamp_values else None,
        "timestamp_max": max(timestamp_values) if timestamp_values else None,
        "coverage": {
            "rows": batch.row_count,
            "rows_with_timestamp": len(timestamp_values),
            "distinct_instruments": len(distinct_instruments),
        },
        "sizes": {"response_bytes": batch.byte_count, "rows": batch.row_count},
        "quote_freshness": {
            "timestamp_min": min(timestamp_values) if timestamp_values else None,
            "timestamp_max": max(timestamp_values) if timestamp_values else None,
            "rows_with_timestamp": len(timestamp_values),
        },
    }
    if batch.capability in {"option_quote_history", "stock_quote_history"}:
        valid_quotes = 0
        crossed = 0
        zero_bid = 0
        for row in rows:
            bid = row.get("bid")
            ask = row.get("ask")
            if isinstance(bid, (int, float)) and isinstance(ask, (int, float)):
                if bid == 0:
                    zero_bid += 1
                if ask < bid:
                    crossed += 1
                elif bid >= 0 and ask > 0:
                    valid_quotes += 1
        summary["quote_metrics"] = {
            "valid_quotes": valid_quotes,
            "crossed_quotes": crossed,
            "zero_bid_quotes": zero_bid,
            "valid_fraction": (valid_quotes / len(rows)) if rows else 0.0,
        }
    elif batch.capability == "option_greeks_first_order":
        delta_call_positive = 0
        delta_put_negative = 0
        vega_nonnegative = 0
        theta_nonpositive = 0
        iv_positive = 0
        for row in rows:
            right = str(row.get("right", "")).upper()
            delta = row.get("delta")
            if isinstance(delta, (int, float)):
                if right in {"C", "CALL"} and delta > 0:
                    delta_call_positive += 1
                if right in {"P", "PUT"} and delta < 0:
                    delta_put_negative += 1
            if isinstance(row.get("vega"), (int, float)) and row["vega"] >= 0:
                vega_nonnegative += 1
            if isinstance(row.get("theta"), (int, float)) and row["theta"] <= 0:
                theta_nonpositive += 1
            if isinstance(row.get("implied_vol"), (int, float)) and row["implied_vol"] > 0:
                iv_positive += 1
        summary["greek_metrics"] = {
            "rows": len(rows),
            "call_delta_positive": delta_call_positive,
            "put_delta_negative": delta_put_negative,
            "vega_nonnegative": vega_nonnegative,
            "theta_nonpositive": theta_nonpositive,
            "implied_vol_positive": iv_positive,
        }
    elif batch.capability == "option_open_interest":
        available = sum(
            1
            for row in rows
            if isinstance(row.get("open_interest"), (int, float))
            and row["open_interest"] >= 0
        )
        summary["open_interest_metrics"] = {
            "rows": len(rows),
            "nonnegative_rows": available,
            "availability_provenance": (
                "source timestamp only; prior-session release must be verified"
            ),
        }
    elif batch.capability == "stock_ohlc":
        valid_bars = sum(
            1
            for row in rows
            if all(
                isinstance(row.get(field), (int, float))
                for field in ("open", "high", "low", "close")
            )
            and row["high"] >= row["low"]
        )
        summary["bar_metrics"] = {"valid_bars": valid_bars, "rows": len(rows)}
    elif batch.capability in {"option_list_expirations", "option_list_strikes"}:
        summary["listing_metrics"] = {
            "distinct_symbols": len(
                {str(row.get("symbol")) for row in rows if row.get("symbol") is not None}
            ),
            "rows": len(rows),
        }
    elif batch.capability == "option_trade_history":
        summary["trade_metrics"] = {
            "rows": len(rows),
            "positive_size_rows": sum(
                1 for row in rows if isinstance(row.get("size"), (int, float)) and row["size"] > 0
            ),
        }
    return summary


class ThetaV3Provider:
    """Theta Terminal v3 provider: plan always; execute only with explicit rights."""

    name = PROVIDER_NAME
    synthetic = False

    def __init__(
        self,
        config: LoadedConfig,
        rights: RightsPolicy | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        transport: Transport | None = None,
        limits: ProviderLimits | None = None,
        retry_policy: RetryPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config
        self.rights = rights or RightsPolicy()
        self.base_url = validate_loopback_base_url(base_url)
        self.transport = transport
        self.limits = limits or provider_limits_from_config(config)
        self.retry_policy = retry_policy or RetryPolicy()
        self._clock = clock or (lambda: datetime.now(UTC))

    def _config_allows_real_data(self) -> bool:
        raw = config_raw(self.config)
        limits = raw.get("limits")
        return isinstance(limits, Mapping) and bool(limits.get("allow_real_data"))

    def capabilities(self) -> CapabilityReport:
        rights_status = self.rights.status_for(provider=PROVIDER_NAME)
        if not self._config_allows_real_data():
            rights_status = "BLOCKED_REAL_DATA"
        capabilities: dict[str, CapabilityStatus] = {}
        for name, spec in ROUTE_SPECS.items():
            if not self._config_allows_real_data():
                status = "blocked"
                reason = "BLOCKED_REAL_DATA: real_data disabled by config limits"
            elif rights_status != "APPROVED":
                status = "blocked"
                reason = f"BLOCKED_REAL_DATA: rights scope status is {rights_status}"
            elif not self.rights.allows("real_data", provider=PROVIDER_NAME):
                status = "blocked"
                reason = "BLOCKED_REAL_DATA: rights scope does not permit real_data"
            else:
                status = "documented_unverified"
                reason = (
                    "endpoint documented; entitlement, version and schema require "
                    "an explicitly approved bounded probe"
                )
            capabilities[name] = CapabilityStatus(
                name=name,
                endpoint=spec.endpoint,
                status=status,
                reason=reason,
                entitlement=spec.entitlement,
                synthetic=False,
                schema_version=SCHEMA_VERSION if spec.endpoint else None,
                required_rights=("real_data",),
                documented_fields=spec.csv_fields,
            )
        blocked_reason = None if rights_status == "APPROVED" else "BLOCKED_REAL_DATA"
        return CapabilityReport(
            provider=PROVIDER_NAME,
            provider_version=PROVIDER_VERSION,
            synthetic=False,
            rights_status=rights_status,
            capabilities=capabilities,
            blocked_reason=blocked_reason,
            parser_version=PARSER_VERSION,
            schema_version=SCHEMA_VERSION,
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
        min_date, max_date = config_date_bounds(self.config)
        scope_id = self.rights.scope_id_for(PROVIDER_NAME) or "BLOCKED_REAL_DATA"
        return build_theta_v3_plan(
            capability=capability,
            asset=asset,
            symbol=symbol,
            date=date,
            expiration=expiration,
            interval=interval,
            extra_params=extra_params,
            rights_scope_id=scope_id,
            base_url=self.base_url,
            min_date=min_date,
            max_date=max_date,
            dry_run=dry_run,
            max_retries=self.retry_policy.max_retries,
        )

    def _authorize_execute(self, approval_reference: str | None) -> Any:
        if approval_reference is None or not approval_reference.strip():
            raise ProviderRightsError("explicit approval reference is required to execute")
        try:
            ensure_permission(self.config, "real_data", provider=PROVIDER_NAME)
        except RightsError as exc:
            raise ProviderRightsError(str(exc)) from exc
        manifest = self.rights.require("real_data", provider=PROVIDER_NAME)
        if not manifest.approval_reference or manifest.approval_reference != approval_reference:
            raise ProviderRightsError(
                "approval reference does not match the approved rights manifest"
            )
        return manifest

    def fetch(
        self,
        plan: RequestPlan,
        *,
        approval_reference: str | None = None,
        transport: Transport | None = None,
        quota: ProviderQuotaTracker | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter_seconds: float = 0.0,
        **kwargs: Any,
    ) -> RawBatch:
        """Execute one approved probe; fail closed before any network access."""

        del kwargs
        if plan.provider != PROVIDER_NAME or plan.synthetic:
            raise ProviderResponseError("plan does not belong to theta_v3")
        spec = ROUTE_SPECS.get(plan.capability)
        if spec is None:
            raise ConfigError(f"unsupported theta_v3 capability: {plan.capability}")
        manifest = self._authorize_execute(approval_reference)
        if plan.rights_scope_id != manifest.scope_id:
            raise ProviderRightsError(
                "request plan rights_scope_id does not match approved rights scope"
            )
        expected_hash = canonical_request_hash(
            provider=PROVIDER_NAME,
            provider_version=PROVIDER_VERSION,
            endpoint=spec.endpoint,
            params=plan.params,
            entitlement_scope=manifest.scope_id,
        )
        if expected_hash != plan.request_hash:
            raise ProviderResponseError("request plan hash does not match its immutable fields")
        _validate_loopback_url(plan.url)
        tracker = quota or ProviderQuotaTracker(self.limits)
        if plan.estimated_requests > self.limits.max_requests:
            raise ProviderQuotaError("plan request estimate exceeds configured request cap")
        chosen_transport = transport or self.transport or LoopbackHttpTransport()
        response = execute_with_retries(
            plan,
            chosen_transport,
            policy=self.retry_policy,
            quota=tracker,
            sleep=sleep,
            jitter_seconds=jitter_seconds,
        )
        schema_version = validate_response_headers(response.headers)
        rows = parse_theta_v3_csv(
            plan.capability,
            response.body,
            headers=response.headers,
            max_bytes=self.limits.max_response_bytes,
        )
        return RawBatch(
            provider=PROVIDER_NAME,
            provider_version=PROVIDER_VERSION,
            schema_version=schema_version,
            capability=plan.capability,
            request_hash=plan.request_hash,
            rights_scope_id=manifest.scope_id,
            synthetic=False,
            fields=spec.csv_fields,
            rows=tuple(rows),
            byte_count=len(response.body),
            status_code=response.status_code,
            latency_ms=response.latency_ms,
            parser_version=PARSER_VERSION,
        )


parse_csv_response = parse_theta_v3_csv


__all__ = [
    "ALLOWED_INTERVALS",
    "DEFAULT_BASE_URL",
    "PARSER_VERSION",
    "PROVIDER_NAME",
    "PROVIDER_VERSION",
    "ROUTE_SPECS",
    "SCHEMA_VERSION",
    "LoopbackHttpTransport",
    "RouteSpec",
    "ThetaV3Provider",
    "build_theta_v3_plan",
    "build_theta_v3_url",
    "config_date_bounds",
    "execute_with_retries",
    "is_retryable_status",
    "parse_csv_response",
    "parse_retry_after",
    "parse_theta_v3_csv",
    "summarize_raw_batch",
    "validate_loopback_base_url",
    "validate_response_headers",
]
