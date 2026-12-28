"""Local-only FFA fixture adapter schema/export (M10; no trade endpoint)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import config_raw
from ..evaluation.forecast_contract import validate_forecast_record
from ..exceptions import ConfigError
from ..provenance import atomic_write_json
from ..types import LoadedConfig

FFA_SCHEMA_VERSION = "1.0"


def export_ffa_fixture(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    output_dir: str | Path,
) -> dict[str, Any]:
    """Export sanitized aggregate/forecast fixture metadata; never raw quotes."""

    raw = config_raw(config)
    if raw["mode"] != "synthetic":
        raise ConfigError("FFA fixture export is synthetic/local only without rights approval")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    example_path = config.root / "contracts" / "forecast.example.json"
    if not example_path.is_file():
        raise ConfigError(f"forecast example contract missing: {example_path}")
    forecast = json.loads(example_path.read_text(encoding="utf-8"))
    validated = validate_forecast_record(
        forecast, expected_rights_scope="synthetic-local"
    )
    payload = {
        "schema_version": FFA_SCHEMA_VERSION,
        "kind": "mjepa_ffa_fixture",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "trade_endpoint": None,
        "orders_enabled": False,
        "forecast": validated,
        "usage_note": "Fixture contract only; FFA owns search/execution; no raw records.",
    }
    path = out / "ffa_fixture.json"
    atomic_write_json(path, payload, canonical=True)
    return {
        "path": str(path),
        "schema_version": FFA_SCHEMA_VERSION,
        "synthetic": True,
        "orders_enabled": False,
        "trade_endpoint": None,
        "forecast_id": validated["forecast_id"],
    }


__all__ = ["FFA_SCHEMA_VERSION", "export_ffa_fixture"]
