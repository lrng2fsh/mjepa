"""Read-only structural audit of an existing local ThetaData SDK probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..exceptions import ConfigError, RightsError
from ..provenance import sha256_file
from ..providers.rights import RightsPolicy

ASSETS = ("SPY", "QQQ", "NVDA")
TABLES = ("quotes", "greeks", "open_interest")
KEY = ["symbol", "expiration", "strike", "right", "timestamp"]
REQUIRED = {
    "quotes": set(KEY) | {"bid", "ask"},
    "greeks": set(KEY) | {"underlying_timestamp", "underlying_price", "implied_vol"},
    "open_interest": set(KEY) | {"open_interest"},
}


def _load_table(path: Path, required: set[str]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, compression="gzip")
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read probe file {path.name}: {type(exc).__name__}") from None
    missing = required - set(frame.columns)
    if missing:
        raise ConfigError(f"probe file {path.name} missing columns: {sorted(missing)}")
    frame = frame[list(sorted(required))].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    if frame["timestamp"].isna().any():
        raise ConfigError(f"probe file {path.name} has invalid timestamps")
    if "underlying_timestamp" in frame:
        frame["underlying_timestamp"] = pd.to_datetime(
            frame["underlying_timestamp"], utc=True, errors="coerce"
        )
    return frame


def audit_local_probe(
    probe_root: Path, rights_path: Path, *, expected_scope_id: str
) -> dict[str, Any]:
    """Verify hashes and key/timestamp coverage; never return market records."""

    policy = RightsPolicy.from_file(rights_path)
    manifest_rights = policy.require("derived", provider="theta_v3", scope_id=expected_scope_id)
    if manifest_rights.provider != "theta_v3":
        raise RightsError("probe rights scope provider mismatch")
    manifest_path = probe_root / "probe_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read probe manifest: {type(exc).__name__}") from None
    if not isinstance(manifest, dict) or manifest.get("rights_scope_id") != expected_scope_id:
        raise RightsError("probe manifest rights scope mismatch")
    if manifest.get("synthetic") is not False:
        raise ConfigError("expected a real local probe manifest")
    probe_date = manifest.get("probe_date")
    if not isinstance(probe_date, str):
        raise ConfigError("probe manifest date is missing")
    assets = manifest.get("assets")
    if not isinstance(assets, dict):
        raise ConfigError("probe manifest asset summary is missing")

    result: dict[str, Any] = {
        "status": "STRUCTURAL_ONLY",
        "decision_eligible": False,
        "scientific_gate_pass": False,
        "probe_date": probe_date,
        "rights_scope_id": expected_scope_id,
        "assets": {},
        "canonical_blockers": [
            "vendor publication/available_ts not established",
            "first-order Greek response lacks gamma, rate and dividend yield",
            "underlying_price is an observation, not OHLCV",
            "single session cannot support chronological research roles",
        ],
    }
    for asset in ASSETS:
        entries = assets.get(asset)
        if not isinstance(entries, dict):
            raise ConfigError(f"probe manifest missing asset {asset}")
        frames: dict[str, pd.DataFrame] = {}
        for table in TABLES:
            entry = entries.get(table)
            if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
                raise ConfigError(f"probe manifest missing {asset} {table} hash")
            path = probe_root / probe_date / f"{asset}_{table}.csv.gz"
            if not path.is_file() or sha256_file(path) != entry["sha256"]:
                raise ConfigError(f"probe hash mismatch for {asset} {table}")
            frame = _load_table(path, REQUIRED[table])
            if len(frame) != entry.get("rows"):
                raise ConfigError(f"probe row count mismatch for {asset} {table}")
            if frame.empty:
                raise ConfigError(f"probe file is empty for {asset} {table}")
            if not frame.empty and not frame["symbol"].eq(asset).all():
                raise ConfigError(f"probe asset mismatch for {asset} {table}")
            frames[table] = frame
        quotes = frames["quotes"]
        greeks = frames["greeks"]
        oi = frames["open_interest"]
        matched = quotes[KEY].merge(greeks[KEY].drop_duplicates(), on=KEY, how="inner")
        bid = pd.to_numeric(quotes["bid"], errors="coerce")
        ask = pd.to_numeric(quotes["ask"], errors="coerce")
        underlying = greeks["underlying_timestamp"]
        spot = pd.to_numeric(greeks["underlying_price"], errors="coerce")
        result["assets"][asset] = {
            "quote_rows": len(quotes),
            "greek_rows": len(greeks),
            "open_interest_rows": len(oi),
            "quote_timestamp_count": int(quotes["timestamp"].nunique()),
            "greek_timestamp_count": int(greeks["timestamp"].nunique()),
            "exact_quote_greek_key_matches": len(matched),
            "duplicate_quote_keys": int(quotes.duplicated(KEY).sum()),
            "duplicate_greek_keys": int(greeks.duplicated(KEY).sum()),
            "positive_non_crossed_quote_fraction": round(
                float(((bid > 0) & (ask >= bid)).mean()), 6
            ),
            "underlying_timestamp_missing": int(underlying.isna().sum()),
            "underlying_timestamp_after_greek": int((underlying > greeks["timestamp"]).sum()),
            "underlying_price_nonpositive_or_missing": int((~(spot > 0)).sum()),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit an existing local ThetaData probe")
    parser.add_argument("--probe-root", type=Path, required=True)
    parser.add_argument("--rights", type=Path, required=True)
    parser.add_argument("--scope-id", required=True)
    args = parser.parse_args()
    report = audit_local_probe(args.probe_root, args.rights, expected_scope_id=args.scope_id)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
