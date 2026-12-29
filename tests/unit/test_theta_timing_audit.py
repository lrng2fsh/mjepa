from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from mjepa.data.theta_timing_audit import audit_local_theta_timing
from mjepa.exceptions import ConfigError
from mjepa.provenance import sha256_file


def test_timing_audit_counts_observed_lags_without_claiming_availability(
    tmp_path: Path,
) -> None:
    dates = ("2026-07-01", "2026-08-03")
    files: dict[str, dict[str, dict[str, str]]] = {}
    for day in dates:
        folder = tmp_path / day
        folder.mkdir()
        greek_path = folder / "SPY_greeks.csv.gz"
        oi_path = folder / "SPY_open_interest.csv.gz"
        pd.DataFrame(
            {
                "timestamp": [f"{day}T09:35:00-04:00", f"{day}T09:40:00-04:00"],
                "underlying_timestamp": [
                    f"{day}T09:35:00-04:00",
                    f"{day}T09:39:00-04:00",
                ],
            }
        ).to_csv(greek_path, index=False, compression="gzip")
        oi_time = "06:30:00" if day == dates[0] else "09:35:00"
        pd.DataFrame({"timestamp": [f"{day}T{oi_time}-04:00"]}).to_csv(
            oi_path, index=False, compression="gzip"
        )
        files[day] = {
            greek_path.name: {"sha256": sha256_file(greek_path)},
            oi_path.name: {"sha256": sha256_file(oi_path)},
        }
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "synthetic": False,
                "rights_scope_id": "local-test",
                "dates": list(dates),
                "files": files,
            }
        ),
        encoding="utf-8",
    )
    report = audit_local_theta_timing(tmp_path, assets=("SPY",))
    assert report["greek_sample_rows"] == 4
    assert report["underlying_timestamp_equal_greek"] == 2
    assert report["underlying_timestamp_before_greek"] == 2
    assert report["underlying_timestamp_after_greek"] == 0
    assert report["oi_rows_after_session_open"] == 1
    assert report["greek_files_with_explicit_availability_column"] == 0
    assert report["canonical_decision_eligible"] is False
    (tmp_path / dates[0] / "SPY_greeks.csv.gz").write_bytes(b"tampered")
    with pytest.raises(ConfigError, match="hash mismatch"):
        audit_local_theta_timing(tmp_path, assets=("SPY",))
