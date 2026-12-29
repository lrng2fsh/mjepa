"""Read-only timing audit of local ThetaData research files.

The audit reports counts only. Matching event timestamps does not establish a
historical provider publication or decision availability timestamp.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from ..exceptions import ConfigError
from ..provenance import sha256_file
from .calendar import session_bounds_open_close

ASSETS = ("SPY", "QQQ", "NVDA")
EASTERN = ZoneInfo("America/New_York")


def _monthly_first_sessions(dates: list[str]) -> list[str]:
    first: dict[str, str] = {}
    for day in sorted(dates):
        first.setdefault(day[:7], day)
    return list(first.values())


def _verified_file(root: Path, files: dict[str, Any], day: str, name: str) -> Path:
    entry = files.get(day, {}).get(name)
    path = root / day / name
    if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
        raise ConfigError(f"timing manifest has no hash for {day}/{name}")
    if not path.is_file() or sha256_file(path) != entry["sha256"]:
        raise ConfigError(f"timing file hash mismatch for {day}/{name}")
    return path


def _read_timestamps(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, usecols=list(columns), compression="gzip")
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read timing columns from {path.name}: {exc}") from None
    for column in columns:
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    return frame


def audit_local_theta_timing(
    raw_root: Path, *, assets: tuple[str, ...] = ASSETS
) -> dict[str, Any]:
    """Audit all OI files and one Greek session per available calendar month."""

    manifest_path = raw_root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read raw timing manifest: {type(exc).__name__}") from None
    if not isinstance(manifest, dict) or manifest.get("synthetic") is not False:
        raise ConfigError("timing audit requires a real local raw manifest")
    dates = manifest.get("dates")
    files = manifest.get("files")
    if not isinstance(dates, list) or not dates or not isinstance(files, dict):
        raise ConfigError("timing manifest has no dates or files")
    if not all(isinstance(day, str) and len(day) == 10 for day in dates):
        raise ConfigError("timing manifest contains an invalid session date")
    sample_dates = _monthly_first_sessions(dates)
    oi_rows = 0
    oi_invalid = 0
    oi_after_open = 0
    oi_wrong_date = 0
    oi_times: Counter[str] = Counter()
    greek_rows = 0
    greek_invalid = 0
    greek_underlying_after = 0
    greek_underlying_before = 0
    greek_underlying_equal = 0
    greek_availability_columns = 0
    for day in sorted(dates):
        open_ts, _ = session_bounds_open_close(day)
        for asset in assets:
            name = f"{asset}_open_interest.csv.gz"
            path = _verified_file(raw_root, files, day, name)
            oi = _read_timestamps(path, ("timestamp",))
            timestamp = oi["timestamp"]
            oi_rows += len(oi)
            oi_invalid += int(timestamp.isna().sum())
            oi_after_open += int((timestamp > pd.Timestamp(open_ts)).sum())
            local = timestamp.dt.tz_convert(EASTERN)
            oi_wrong_date += int((local.dt.strftime("%Y-%m-%d") != day).sum())
            oi_times.update(local.dt.strftime("%H:%M").dropna().tolist())
    for day in sample_dates:
        for asset in assets:
            name = f"{asset}_greeks.csv.gz"
            path = _verified_file(raw_root, files, day, name)
            headers = set(pd.read_csv(path, nrows=0).columns)
            if headers & {"available_ts", "published_ts", "publication_ts"}:
                greek_availability_columns += 1
            greeks = _read_timestamps(path, ("timestamp", "underlying_timestamp"))
            option_ts = greeks["timestamp"]
            underlying_ts = greeks["underlying_timestamp"]
            greek_rows += len(greeks)
            greek_invalid += int((option_ts.isna() | underlying_ts.isna()).sum())
            greek_underlying_after += int((underlying_ts > option_ts).sum())
            greek_underlying_before += int((underlying_ts < option_ts).sum())
            greek_underlying_equal += int((underlying_ts == option_ts).sum())
    return {
        "schema_version": "1.0",
        "status": "STRUCTURAL_TIMING_ONLY",
        "canonical_decision_eligible": False,
        "rights_scope_id": manifest.get("rights_scope_id"),
        "raw_manifest_sha256": sha256_file(manifest_path),
        "all_session_count": len(dates),
        "greek_sample_policy": "first available session per calendar month, all assets",
        "greek_sample_session_count": len(sample_dates),
        "greek_sample_file_count": len(sample_dates) * len(assets),
        "greek_sample_rows": greek_rows,
        "greek_invalid_timestamps": greek_invalid,
        "underlying_timestamp_after_greek": greek_underlying_after,
        "underlying_timestamp_before_greek": greek_underlying_before,
        "underlying_timestamp_equal_greek": greek_underlying_equal,
        "greek_files_with_explicit_availability_column": greek_availability_columns,
        "oi_file_count": len(dates) * len(assets),
        "oi_rows": oi_rows,
        "oi_invalid_timestamps": oi_invalid,
        "oi_rows_after_session_open": oi_after_open,
        "oi_rows_with_wrong_local_session_date": oi_wrong_date,
        "oi_local_time_counts": dict(sorted(oi_times.items())),
        "availability_note": (
            "event and underlying timestamps do not establish historical "
            "publication or decision availability of option Greeks"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit local ThetaData timestamp structure")
    parser.add_argument("--raw-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit_local_theta_timing(args.raw_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
