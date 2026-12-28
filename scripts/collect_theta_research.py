"""Bounded local ThetaData option collection for the restricted ETF study.

Reads limits from the selected config, fetches 5-minute option quotes, first-order
Greeks and open interest for SPY/QQQ/NVDA one session at a time, and writes raw
files only under the ignored ``data/real_research_raw`` directory. No cloud,
external transfer, stock endpoint, or sealed-holdout window is accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

from mjepa.config import load_config
from mjepa.data.calendar import trading_sessions
from mjepa.provenance import atomic_write_json


def _load_client(env_file: str | None) -> Any:
    from thetadata import ThetaClient

    return ThetaClient(
        dotenv_path=env_file,
        dataframe_type="pandas",
        api_key=os.getenv("THETADATA_API_KEY"),
    )


def _fetch_one(
    client: Any,
    root: Path,
    asset: str,
    session: date,
    capability: str,
) -> dict[str, Any]:
    day_dir = root / session.isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)
    suffix = "open_interest" if capability == "open_interest" else capability
    path = day_dir / f"{asset}_{suffix}.csv.gz"
    started = time.perf_counter()
    if path.is_file() and path.stat().st_size > 0:
        return {
            "asset": asset,
            "date": session.isoformat(),
            "table": suffix,
            "ok": True,
            "skipped": True,
            "sec": 0.0,
        }
    last_error = ""
    for attempt in range(1, 5):
        try:
            if capability == "quotes":
                frame = client.option_history_quote(
                    asset,
                    expiration="*",
                    interval="5m",
                    date=session,
                    strike_range=5,
                    right="both",
                    max_dte=21,
                    start_time="09:30:00",
                    end_time="16:00:00",
                )
            elif capability == "greeks":
                frame = client.option_history_greeks_first_order(
                    asset,
                    expiration="*",
                    interval="5m",
                    date=session,
                    strike_range=2,
                    right="both",
                    start_time="09:30:00",
                    end_time="16:00:00",
                )
            elif capability == "open_interest":
                frame = client.option_history_open_interest(
                    asset,
                    expiration="*",
                    date=session,
                    strike_range=5,
                    right="both",
                    max_dte=21,
                )
            else:
                raise ValueError(f"unsupported capability: {capability}")
            tmp = path.with_suffix(path.suffix + ".tmp")
            frame.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(path)
            return {
                "asset": asset,
                "date": session.isoformat(),
                "table": suffix,
                "rows": int(len(frame)),
                "ok": True,
                "attempt": attempt,
                "sec": round(time.perf_counter() - started, 2),
            }
        except Exception as exc:  # noqa: BLE001 - record provider error and retry
            last_error = f"{type(exc).__name__}: {str(exc).splitlines()[0][:220]}"
            if attempt < 4:
                time.sleep(min(2 ** attempt, 10))
    return {
        "asset": asset,
        "date": session.isoformat(),
        "table": suffix,
        "ok": False,
        "error": last_error,
        "sec": round(time.perf_counter() - started, 2),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(root: Path, dates: list[str]) -> dict[str, Any]:
    assets = ["SPY", "QQQ", "NVDA"]
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "synthetic": False,
        "rights_scope_id": "theta_v3-operator-authorized-local-2026-12-28",
        "source": (
            "ThetaData SDK option_history_greeks_first_order "
            "(bid/ask + Greeks) / option_history_open_interest"
        ),
        "assets": assets,
        "dates": dates,
        "files": {},
        "notes": [
            "local research raw data; ignored by Git",
            "option data from active STANDARD subscription; stock endpoints denied",
            "first-order Greeks fetched with strike_range=2 (4 near-ATM strikes per expiration)",
            "open interest fetched with strike_range=5 and max_dte=21",
            "second-order Greeks require PROFESSIONAL subscription and were not used",
            "availability/publication timestamps not supplied by SDK; "
            "analysis must state assumption",
        ],
    }
    for session in dates:
        day_dir = root / session
        manifest["files"][session] = {}
        if not day_dir.is_dir():
            continue
        for path in sorted(day_dir.glob("*.csv.gz")):
            manifest["files"][session][path.name] = {
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
    atomic_write_json(root / "manifest.json", manifest, canonical=False)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-07-01", help="exclusive end date")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--raw-root", default="data/real_research_raw")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    config = load_config(Path(args.config))
    limits = config.raw["limits"]
    assert isinstance(limits, dict)
    max_requests = int(limits["max_pilot_requests"])
    config_concurrency = int(limits["provider_concurrency"])
    workers = min(max(1, int(args.workers)), config_concurrency)
    root = (config.root / str(args.raw_root)).resolve()

    start = date.fromisoformat(str(args.start))
    end = date.fromisoformat(str(args.end))
    sessions = trading_sessions(start, end)
    # Exclude end date (trading_sessions is inclusive) and the sealed-holdout
    # window F = [2025-07-01, 2026-01-01). New extended dates after F are allowed.
    sealed_start = date.fromisoformat("2025-07-01")
    sealed_end = date.fromisoformat("2026-01-01")
    sessions = [
        session
        for session in sessions
        if session < end and not (sealed_start <= session < sealed_end)
    ]
    assets = ("SPY", "QQQ", "NVDA")
    # The first-order Greek response carries bid/ask identical to the quote
    # endpoint on overlapping keys; one greeks request per asset/day is enough.
    capabilities = ("greeks", "open_interest")
    tasks = [
        (asset, session, capability)
        for session in sessions
        for asset in assets
        for capability in capabilities
    ]
    existing = [
        task
        for task in tasks
        if (root / task[1].isoformat() / f"{task[0]}_{task[2]}.csv.gz").is_file()
    ]
    pending = [task for task in tasks if task not in existing]
    print(
        json.dumps(
            {
                "sessions": len(sessions),
                "planned_requests": len(tasks),
                "already_present": len(existing),
                "pending_requests": len(pending),
                "max_pilot_requests": max_requests,
                "workers": workers,
                "raw_root": str(root),
                "dry_run": bool(args.dry_run),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if len(tasks) > max_requests:
        raise SystemExit(
            f"planned requests {len(tasks)} exceed max_pilot_requests={max_requests}"
        )
    if args.dry_run:
        return 0
    client = _load_client(args.env_file)
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                _fetch_one,
                client,
                root,
                asset,
                session,
                capability,
            )
            for asset, session, capability in pending
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if not result.get("ok") or index % 50 == 0 or index == len(futures):
                print(
                    json.dumps(
                        {
                            "done": index,
                            "of": len(futures),
                            "ok": result.get("ok"),
                            "last": f"{result.get('asset')}/"
                            f"{result.get('date')}/{result.get('table')}",
                            "errors": sum(1 for item in results if not item.get("ok")),
                            "elapsed_s": round(time.perf_counter() - started, 1),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    failed = [item for item in results if not item.get("ok")]
    state_path = root / "collection_state.json"
    payload = {
        "planned_requests": len(tasks),
        "already_present": len(existing),
        "attempted_requests": len(pending),
        "succeeded": sum(1 for item in results if item.get("ok")),
        "failed": failed,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "results": results,
    }
    atomic_write_json(state_path, payload, canonical=False)
    dates = sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and path.name[:2] == "20"
    )
    manifest = _write_manifest(root, dates)
    print(
        json.dumps(
            {
                "status": "OK" if not failed else "PARTIAL",
                "failed_count": len(failed),
                "manifest_dates": len(dates),
                "manifest_files": sum(len(v) for v in manifest["files"].values()),
                "elapsed_s": round(time.perf_counter() - started, 2),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
