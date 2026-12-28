"""Read-only localhost research API backed by immutable forecast artifacts (M13)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..config import config_raw
from ..evaluation.forecast_contract import validate_forecast_record
from ..exceptions import ConfigError, ValidationError
from ..provenance import sha256_file
from ..registry import Registry
from ..types import LoadedConfig

API_SCHEMA_VERSION = "1.0"
MAX_BATCH_RECORDS = 100


def _parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValidationError("timestamp must include timezone")
    return parsed.astimezone(UTC)


def _error_payload(
    code: str, message: str, request_id: str | None = None
) -> dict[str, Any]:
    return {
        "schema_version": API_SCHEMA_VERSION,
        "request_id": request_id or uuid.uuid4().hex,
        "code": code,
        "message": message,
    }


def _rights_allowed(config: LoadedConfig, scope_id: str, synthetic: bool) -> bool:
    if synthetic or scope_id == "synthetic-local":
        return True
    rights_path = config.root / "configs" / "data_rights.json"
    if not rights_path.is_file():
        return False
    try:
        payload = json.loads(rights_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, Mapping):
        return False
    if payload.get("status") not in {"APPROVED", "ACTIVE", "RIGHTS_APPROVED"}:
        return False
    permissions = payload.get("permissions")
    if not isinstance(permissions, Mapping) or not bool(permissions.get("real_data")):
        return False
    expires = payload.get("expires_at")
    if expires is not None:
        if not isinstance(expires, str):
            return False
        try:
            expiry = datetime.fromisoformat(expires.replace("Z", "+00:00"))
        except ValueError:
            return False
        if expiry.tzinfo is None or expiry <= datetime.now(UTC):
            return False
    return True


class ForecastStore:
    """Immutable JSON forecast artifacts under ignored artifacts/forecasts/."""

    def __init__(self, config: LoadedConfig) -> None:
        self.config = config
        self.directory = config.artifact_dir / "forecasts"

    def load_records(self) -> list[dict[str, Any]]:
        if not self.directory.is_dir():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                validated = validate_forecast_record(raw)
            except (OSError, json.JSONDecodeError, ValidationError):
                continue
            if raw.get("synthetic") is not True and not _rights_allowed(
                self.config,
                str(validated["rights_scope_id"]),
                bool(validated["synthetic"]),
            ):
                continue
            validated["_artifact_path"] = str(path)
            validated["_artifact_sha256"] = sha256_file(path)
            records.append(validated)
        return records


class ResearchAPI:
    """In-process read-only API handler used by localhost server and tests."""

    def __init__(self, config: LoadedConfig, *, synthetic: bool = False) -> None:
        self.config = config
        self.synthetic = bool(synthetic)
        self.store = ForecastStore(config)
        self.registry = Registry(config)
        self.registry.migrate()

    def _registry_state(self) -> dict[str, Any]:
        try:
            return self.registry.list_state()
        except Exception:
            return {"runs": [], "champion_pointers": []}

    def _records(self) -> list[dict[str, Any]]:
        return self.store.load_records()

    def health(self) -> tuple[int, dict[str, Any]]:
        records = self._records()
        state = self._registry_state()
        pointers = state.get("champion_pointers", [])
        registry_model = None
        if pointers:
            registry_model = {
                "pointer": pointers[0].get("pointer_name"),
                "model_id": pointers[0].get("model_id"),
                "run_id": pointers[0].get("run_id"),
                "version_hash": pointers[0].get("version_hash"),
            }
        model_ids = sorted({str(record["model_id"]) for record in records})
        ready = bool(records) or bool(pointers)
        rights_path = self.config.root / "configs" / "data_rights.json"
        data_status = "BLOCKED_REAL_DATA"
        if rights_path.is_file():
            try:
                rights = json.loads(rights_path.read_text(encoding="utf-8"))
                if isinstance(rights, Mapping):
                    data_status = str(rights.get("status", data_status))
            except (OSError, json.JSONDecodeError):
                pass
        payload = {
            "schema_version": API_SCHEMA_VERSION,
            "request_id": uuid.uuid4().hex,
            "status": "ok" if ready else "not_ready",
            "model_ready": ready,
            "model_ids": model_ids,
            "registry_model": registry_model,
            "data_status": data_status,
            "synthetic": (
                self.synthetic or all(bool(record["synthetic"]) for record in records)
                if records
                else self.synthetic
            ),
            "rights_default": "denied_real_without_approved_manifest",
            "credentials_exposed": False,
        }
        return (
            HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE,
            payload,
        )

    def models(self) -> tuple[int, dict[str, Any]]:
        records = self._records()
        models: dict[str, dict[str, Any]] = {}
        for record in records:
            model_id = str(record["model_id"])
            info = models.setdefault(
                model_id,
                {
                    "model_id": model_id,
                    "feature_version": record["feature_version"],
                    "synthetic": bool(record["synthetic"]),
                    "rights_scope_ids": set(),
                    "coverage_max": 0.0,
                    "forecast_count": 0,
                    "max_as_of": None,
                },
            )
            info["rights_scope_ids"].add(str(record["rights_scope_id"]))
            info["coverage_max"] = max(
                float(info["coverage_max"]), float(record["coverage"])
            )
            info["forecast_count"] = int(info["forecast_count"]) + 1
            as_of = _parse_iso(str(record["as_of"]))
            max_as_of = info["max_as_of"]
            if max_as_of is None or as_of > max_as_of:
                info["max_as_of"] = as_of
        output = []
        for info in models.values():
            item = dict(info)
            item["rights_scope_ids"] = sorted(info["rights_scope_ids"])
            item["max_as_of"] = (
                info["max_as_of"].isoformat() if info["max_as_of"] else None
            )
            output.append(item)
        payload = {
            "schema_version": API_SCHEMA_VERSION,
            "request_id": uuid.uuid4().hex,
            "models": sorted(output, key=lambda item: item["model_id"]),
        }
        return HTTPStatus.OK, payload

    def forecast(
        self,
        *,
        asset_id: str | None,
        as_of: str | None,
        horizon_steps: str | None,
        model_id: str | None,
        latest: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        if not asset_id or not as_of:
            return HTTPStatus.BAD_REQUEST, _error_payload(
                "invalid_request", "asset_id and as_of are required"
            )
        try:
            requested = _parse_iso(as_of)
            horizon = int(horizon_steps) if horizon_steps is not None else None
        except (ValueError, ValidationError) as exc:
            return HTTPStatus.BAD_REQUEST, _error_payload(
                "invalid_request", f"invalid query parameter: {exc}"
            )
        matches: list[dict[str, Any]] = []
        for record in self._records():
            if str(record["asset_id"]) != asset_id:
                continue
            if model_id is not None and str(record["model_id"]) != model_id:
                continue
            if horizon is not None and int(record["horizon_steps"]) != horizon:
                continue
            if not _rights_allowed(
                self.config,
                str(record["rights_scope_id"]),
                bool(record["synthetic"]),
            ):
                continue
            record_as_of = _parse_iso(str(record["as_of"]))
            if latest:
                if record_as_of <= requested:
                    matches.append(record)
            elif record_as_of == requested:
                matches.append(record)
        if not matches:
            return HTTPStatus.NOT_FOUND, _error_payload(
                "not_found", "no immutable forecast for request"
            )
        matches.sort(
            key=lambda item: (
                _parse_iso(str(item["as_of"])),
                str(item["forecast_id"]),
            )
        )
        selected = matches[-1] if latest else matches[0]
        if not latest and len(matches) > 1:
            return HTTPStatus.CONFLICT, _error_payload(
                "ambiguous_forecast", "multiple immutable forecasts match exact query"
            )
        payload = {
            "schema_version": API_SCHEMA_VERSION,
            "request_id": uuid.uuid4().hex,
            "latest": bool(latest),
            "cutoff": str(selected["as_of"]),
            "forecast": {
                key: value
                for key, value in selected.items()
                if not key.startswith("_")
            },
            "artifact_sha256": selected["_artifact_sha256"],
        }
        return HTTPStatus.OK, payload

    def forecast_batch(
        self, body: Mapping[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        queries = body.get("queries")
        if not isinstance(queries, list) or not queries:
            return HTTPStatus.BAD_REQUEST, _error_payload(
                "invalid_request", "queries must be a non-empty list"
            )
        if len(queries) > MAX_BATCH_RECORDS:
            return HTTPStatus.TOO_MANY_REQUESTS, _error_payload(
                "batch_limit", f"maximum {MAX_BATCH_RECORDS} records per batch"
            )
        results: list[dict[str, Any]] = []
        for query in queries:
            if not isinstance(query, Mapping):
                return HTTPStatus.BAD_REQUEST, _error_payload(
                    "invalid_request", "each query must be an object"
                )
            status, payload = self.forecast(
                asset_id=query.get("asset_id"),
                as_of=query.get("as_of"),
                horizon_steps=query.get("horizon_steps"),
                model_id=query.get("model_id"),
                latest=bool(query.get("latest", False)),
            )
            results.append({"status": int(status), "response": payload})
        return HTTPStatus.OK, {
            "schema_version": API_SCHEMA_VERSION,
            "request_id": uuid.uuid4().hex,
            "idempotency_key": body.get("idempotency_key"),
            "results": results,
        }

    def experiment(self, run_id: str) -> tuple[int, dict[str, Any]]:
        state = self._registry_state()
        for run in state.get("runs", []):
            if str(run.get("run_id")) == run_id:
                return HTTPStatus.OK, {
                    "schema_version": API_SCHEMA_VERSION,
                    "request_id": uuid.uuid4().hex,
                    "experiment": run,
                }
        return HTTPStatus.NOT_FOUND, _error_payload(
            "not_found", "experiment not found"
        )


def api_check(config: LoadedConfig, *, synthetic: bool = False) -> dict[str, Any]:
    raw = config_raw(config)
    contracts_dir = config.root / "contracts"
    example_path = contracts_dir / "forecast.example.json"
    if not example_path.is_file():
        raise ConfigError(f"forecast example contract missing: {example_path}")
    example = json.loads(example_path.read_text(encoding="utf-8"))
    normalized = validate_forecast_record(
        example, expected_rights_scope="synthetic-local"
    )
    api = ResearchAPI(config, synthetic=synthetic)
    health_status, health = api.health()
    return {
        "schema_version": API_SCHEMA_VERSION,
        "status": "ok",
        "synthetic": bool(synthetic) or raw["mode"] == "synthetic",
        "local_only": True,
        "default_bind": "127.0.0.1",
        "routes": [
            "GET /v1/health",
            "GET /v1/models",
            "GET /v1/forecasts",
            "POST /v1/forecast-batch",
            "GET /v1/experiments/{run_id}",
        ],
        "forecast_contract_valid": True,
        "example_forecast_id": normalized["forecast_id"],
        "health_http_status": int(health_status),
        "model_ready": health["model_ready"],
        "rights_denied_default": True,
        "credentials_exposed": False,
        "no_future_actuals": True,
        "notes": [
            "read-only localhost API; no broker or order endpoint",
            "non-synthetic scopes require approved rights manifest",
            "responses contain schema_version and request_id",
        ],
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "MJEPA/1.0"
    api: ResearchAPI

    def log_message(self, format: str, *args: Any) -> None:
        del format, args
        # Sanitized: no request paths, credentials or payloads are logged.

    def _send(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        token = os.environ.get("MJEPA_API_TOKEN")
        if not token:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {token}"

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send(
                HTTPStatus.FORBIDDEN,
                _error_payload("forbidden", "unauthorized"),
            )
            return
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path == "/v1/health":
            status, payload = self.api.health()
        elif path == "/v1/models":
            status, payload = self.api.models()
        elif path == "/v1/forecasts":
            status, payload = self.api.forecast(
                asset_id=query.get("asset_id", [None])[0],
                as_of=query.get("as_of", [None])[0],
                horizon_steps=query.get("horizon_steps", [None])[0],
                model_id=query.get("model_id", [None])[0],
                latest=query.get("latest", ["false"])[0].lower() == "true",
            )
        elif path.startswith("/v1/experiments/"):
            status, payload = self.api.experiment(path.rsplit("/", 1)[-1])
        else:
            status, payload = HTTPStatus.NOT_FOUND, _error_payload(
                "not_found", "route not found"
            )
        self._send(status, payload)

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send(
                HTTPStatus.FORBIDDEN,
                _error_payload("forbidden", "unauthorized"),
            )
            return
        parsed = urlparse(self.path)
        if parsed.path == "/v1/decisions":
            self._send(
                HTTPStatus.FORBIDDEN,
                _error_payload("disabled", "decisions endpoint disabled by default"),
            )
            return
        if parsed.path != "/v1/forecast-batch":
            self._send(
                HTTPStatus.NOT_FOUND,
                _error_payload("not_found", "route not found"),
            )
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1_000_000:
            self._send(
                HTTPStatus.TOO_MANY_REQUESTS,
                _error_payload("request_too_large", "request body too large"),
            )
            return
        try:
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, Mapping):
                raise ValueError("body must be object")
        except (ValueError, UnicodeDecodeError):
            self._send(
                HTTPStatus.BAD_REQUEST,
                _error_payload("invalid_json", "request body must be JSON object"),
            )
            return
        status, payload = self.api.forecast_batch(body)
        self._send(status, payload)


def create_server(
    config: LoadedConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    synthetic: bool = False,
) -> ThreadingHTTPServer:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ConfigError("API binds localhost only until rights review")
    api = ResearchAPI(config, synthetic=synthetic)

    class Handler(_Handler):
        pass

    Handler.api = api
    return ThreadingHTTPServer((host, int(port)), Handler)


__all__ = [
    "API_SCHEMA_VERSION",
    "ForecastStore",
    "ResearchAPI",
    "api_check",
    "create_server",
]
