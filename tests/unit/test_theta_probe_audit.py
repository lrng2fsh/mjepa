from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from mjepa.data.theta_probe_audit import audit_local_probe
from mjepa.exceptions import ConfigError
from mjepa.provenance import sha256_file


def _probe(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "probe"
    day = root / "2024-01-02"
    day.mkdir(parents=True)
    rights = tmp_path / "rights.json"
    rights.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "scope_id": "mock-scope",
                "provider": "theta_v3",
                "status": "APPROVED",
                "permissions": {"derived": True},
                "approval_reference": "test",
                "expires_at": "2099-01-01",
            }
        ),
        encoding="utf-8",
    )
    assets = {}
    for asset in ("SPY", "QQQ", "NVDA"):
        key = {
            "symbol": asset,
            "expiration": "2024-01-19",
            "strike": "100.0",
            "right": "C",
            "timestamp": "2024-01-02T15:00:00+00:00",
        }
        rows = {
            "quotes": {**key, "bid": "1.0", "ask": "1.1"},
            "greeks": {
                **key,
                "underlying_timestamp": "2024-01-02T14:59:59+00:00",
                "underlying_price": "100.0",
                "implied_vol": "0.2",
            },
            "open_interest": {**key, "open_interest": "10"},
        }
        assets[asset] = {}
        for table, row in rows.items():
            path = day / f"{asset}_{table}.csv.gz"
            with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            assets[asset][table] = {"sha256": sha256_file(path), "rows": 1}
    (root / "probe_manifest.json").write_text(
        json.dumps(
            {
                "probe_date": "2024-01-02",
                "rights_scope_id": "mock-scope",
                "synthetic": False,
                "assets": assets,
            }
        ),
        encoding="utf-8",
    )
    return root, rights


def test_local_probe_audit_reports_structure_without_raw_rows(tmp_path: Path) -> None:
    root, rights = _probe(tmp_path)
    report = audit_local_probe(root, rights, expected_scope_id="mock-scope")
    assert report["status"] == "STRUCTURAL_ONLY"
    assert report["decision_eligible"] is False
    assert report["assets"]["SPY"]["exact_quote_greek_key_matches"] == 1
    assert report["assets"]["SPY"]["underlying_timestamp_after_greek"] == 0
    assert "100.0" not in json.dumps(report)


def test_local_probe_audit_rejects_hash_mismatch(tmp_path: Path) -> None:
    root, rights = _probe(tmp_path)
    with gzip.open(root / "2024-01-02" / "SPY_quotes.csv.gz", "at", encoding="utf-8") as stream:
        stream.write("extra")
    with pytest.raises(ConfigError, match="hash mismatch"):
        audit_local_probe(root, rights, expected_scope_id="mock-scope")
