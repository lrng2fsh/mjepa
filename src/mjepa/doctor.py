"""Environment diagnostics for the offline MJEPA CLI."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import platform
import shutil
import sys
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from . import __version__
from .types import LoadedConfig


def _torch_report(configured_device: str) -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {
            "installed": False,
            "version": None,
            "cuda_available": False,
            "devices": [],
            "configured_device": configured_device,
            "note": "torch not installed; CPU-only M00 checks do not require it",
        }
    try:
        import torch
    except Exception as exc:  # pragma: no cover - defensive environment probe
        return {
            "installed": False,
            "version": None,
            "cuda_available": False,
            "devices": [],
            "configured_device": configured_device,
            "note": f"torch import failed: {type(exc).__name__}",
        }
    devices: list[dict[str, Any]] = []
    cuda_available = False
    try:
        cuda_available = bool(torch.cuda.is_available())
        count = int(torch.cuda.device_count()) if cuda_available else 0
        for index in range(count):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": str(props.name),
                    "total_memory_bytes": int(props.total_memory),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    except Exception as exc:  # pragma: no cover - defensive environment probe
        devices = [{"error": type(exc).__name__}]
    return {
        "installed": True,
        "version": str(getattr(torch, "__version__", "unknown")),
        "cuda_available": cuda_available,
        "devices": devices,
        "configured_device": configured_device,
        "note": "CPU baseline remains available; no driver upgrade is attempted",
    }


def _calendar_report(calendar_name: str, configured_tz: str) -> dict[str, Any]:
    now_utc = datetime.now(UTC)
    zone = ZoneInfo(configured_tz)
    exchange_now = now_utc.astimezone(zone)
    report: dict[str, Any] = {
        "id": calendar_name,
        "timezone": configured_tz,
        "utc_clock": now_utc.isoformat(),
        "exchange_clock": exchange_now.isoformat(),
        "timezone_ok": True,
        "calendar_ok": False,
        "is_session_today": None,
        "session_date_checked": exchange_now.date().isoformat(),
    }
    try:
        from exchange_calendars import get_calendar

        calendar = get_calendar(calendar_name)
        session_date = exchange_now.date().isoformat()
        report["calendar_ok"] = True
        first_session = calendar.first_session.date().isoformat()
        last_session = calendar.last_session.date().isoformat()
        report["first_session"] = first_session
        report["last_session"] = last_session
        if first_session <= session_date <= last_session:
            report["is_session_today"] = bool(calendar.is_session(session_date))
    except Exception as exc:  # pragma: no cover - depends on optional calendar DB
        report["calendar_error"] = type(exc).__name__
    return report


def collect_doctor_report(config: LoadedConfig) -> dict[str, Any]:
    """Build an offline environment report without network access."""

    raw = config.raw
    data = raw["data"]
    train = raw["train"]
    limits = raw["limits"]
    assert isinstance(data, dict)
    assert isinstance(train, dict)
    assert isinstance(limits, dict)

    disk_root = config.root if config.root.exists() else config.path.resolve().parent
    disk = shutil.disk_usage(disk_root)
    bytes_per_decimal_gb = 1_000_000_000

    try:
        mjepa_version = importlib.metadata.version("mjepa")
    except importlib.metadata.PackageNotFoundError:
        mjepa_version = __version__

    return {
        "status": "ok",
        "package": {
            "name": "mjepa",
            "version": mjepa_version,
            "spec_version": raw["spec_version"],
            "module_version": __version__,
            "config_sha256": config.sha256,
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "torch": _torch_report(str(train["device"])),
        "clock_calendar": _calendar_report(str(data["calendar"]), str(data["timezone"])),
        "disk": {
            "path": str(disk_root),
            "total_bytes": int(disk.total),
            "used_bytes": int(disk.used),
            "free_bytes": int(disk.free),
            "free_gb_decimal": round(disk.free / bytes_per_decimal_gb, 6),
            "max_disk_gb_decimal": float(limits["max_disk_gb_decimal"]),
        },
        "network": {
            "enabled": False,
            "outbound_connections_made": 0,
            "note": "doctor performs no network access",
        },
        "safety": {
            "mode": raw["mode"],
            "provider": data["provider"],
            "allow_real_data": bool(limits["allow_real_data"]),
            "allow_cloud": bool(limits["allow_cloud"]),
            "allow_external_decisions": bool(limits["allow_external_decisions"]),
            "approved_spend_usd": float(limits["approved_spend_usd"]),
        },
    }
