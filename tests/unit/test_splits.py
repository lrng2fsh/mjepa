from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from mjepa.config import load_config
from mjepa.data.calendar import (
    decision_times,
    is_trading_session,
    local_session_date,
    session_bounds_open_close,
    trading_sessions,
)
from mjepa.data.schemas import with_record_hash
from mjepa.data.splits import (
    build_split_samples,
    load_split_samples,
    write_split_samples,
)
from mjepa.data.store import CanonicalStore
from mjepa.exceptions import GateError
from tests.conftest import REPO_ROOT


def _bar_row(asset_id: str, session_date: str, decision_ts: datetime) -> dict:
    row = {
        "source_id": "synthetic",
        "schema_version": "1.0.0",
        "source_revision": "synthetic-v1",
        "event_ts": decision_ts,
        "available_ts": decision_ts,
        "ingest_ts": decision_ts,
        "ingest_batch_id": "synthetic-test",
        "quality_flags": 0,
        "instrument_id": asset_id,
        "asset_id": asset_id,
        "session_date": session_date,
        "bar_start_ts": decision_ts - timedelta(minutes=5),
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 1000,
        "adjusted_flag": False,
        "interval_seconds": 300,
        "known_split_factor": None,
        "known_dividend_reference": None,
    }
    return with_record_hash(row)


def _snapshot_row(asset_id: str, session_date: str, decision_ts: datetime) -> dict:
    return {
        "snapshot_hash": f"{asset_id}-{session_date}-{decision_ts.isoformat()}",
        "asset_id": asset_id,
        "decision_ts": decision_ts,
        "feature_version": "canonical-v1",
        "source_partition_hashes": "{}",
        "latest_available_ts": decision_ts,
        "coverage": 1.0,
        "stale_count": 0,
        "validity": True,
        "session_id": session_date,
        "schema_version": "1.0",
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
    }


def _build_80_session_store(
    tmp_path: Path, assets: tuple[str, ...]
) -> tuple[CanonicalStore, list[str]]:
    session_dates = [
        item.isoformat() for item in trading_sessions("2024-01-02", "2024-12-31")[:80]
    ]
    store = CanonicalStore(
        tmp_path,
        provider="synthetic",
        synthetic=True,
        rights_scope_id="synthetic-local",
    )
    bars: list[dict] = []
    snapshots: list[dict] = []
    for asset_id in assets:
        for session_date in session_dates:
            for decision_ts in decision_times(session_date):
                bars.append(_bar_row(asset_id, session_date, decision_ts))
                snapshots.append(_snapshot_row(asset_id, session_date, decision_ts))
    store.write_table("underlying_bars", bars)
    store.write_table("snapshot_manifest", snapshots)
    return store, session_dates


def test_calendar_dst_early_close_and_holidays() -> None:
    winter = decision_times("2024-01-02")
    summer = decision_times("2024-03-11")
    assert winter[0].isoformat() == "2024-01-02T14:35:00+00:00"
    assert summer[0].isoformat() == "2024-03-11T13:35:00+00:00"
    assert len(winter) == 78
    early = decision_times("2024-11-29")
    assert len(early) == 42
    assert early[-1].isoformat() == "2024-11-29T18:00:00+00:00"
    assert is_trading_session("2024-01-02") is True
    assert is_trading_session("2024-01-15") is False  # MLK holiday
    assert [d.isoformat() for d in trading_sessions("2024-01-12", "2024-01-16")] == [
        "2024-01-12",
        "2024-01-16",
    ]
    open_ts, close_ts = session_bounds_open_close("2024-11-29")
    assert close_ts - open_ts == timedelta(hours=3, minutes=30)


@pytest.fixture(scope="module")
def split_store_data(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("splits")
    config_payload = json.loads(
        (REPO_ROOT / "configs" / "v1.json").read_text(encoding="utf-8")
    )
    config_path = root / "repo" / "configs" / "v1.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    config = load_config(config_path)
    store, session_dates = _build_80_session_store(
        root / "canonical", ("SYN_A", "SYN_B")
    )
    return config, store, session_dates


def test_splits_impose_embargo_purge_and_all_roles(split_store_data) -> None:
    config, store, session_dates = split_store_data
    result = build_split_samples(
        config, store, fold_id="D1", synthetic=True
    )
    samples = result["samples"]
    assert result["role_counts"] == {
        "train": 2 * 40 * 31,
        "validation": 2 * 9 * 31,
        "calibration": 2 * 9 * 31,
        "evaluation": 2 * 19 * 31,
    }
    assert len(samples) == 2 * (40 + 9 + 9 + 19) * 31
    assert result["session_ranges"]["train"]["first"] == session_dates[0]
    assert result["session_ranges"]["train"]["last"] == session_dates[39]
    assert result["session_ranges"]["validation"]["first"] == session_dates[41]
    assert result["session_ranges"]["validation"]["last"] == session_dates[49]
    assert result["session_ranges"]["calibration"]["first"] == session_dates[51]
    assert result["session_ranges"]["calibration"]["last"] == session_dates[59]
    assert result["session_ranges"]["evaluation"]["first"] == session_dates[61]
    assert result["session_ranges"]["evaluation"]["last"] == session_dates[79]
    embargo_dates = {session_dates[40], session_dates[50], session_dates[60]}
    sample_dates = {
        local_session_date(row["t"]).isoformat() for row in samples
    }
    assert not (sample_dates & embargo_dates)
    for row in samples:
        session_date = local_session_date(row["t"]).isoformat()
        open_ts, close_ts = session_bounds_open_close(session_date)
        assert row["feature_warmup_start_ts"] < row["context_start_ts"] < row["t"]
        assert row["t"] < row["label_end_ts"] <= close_ts
        assert row["label_available_ts"] >= row["label_end_ts"]
        assert row["label_available_ts"] <= close_ts
        assert row["feature_warmup_start_ts"] >= open_ts
        for field in (
            "feature_warmup_start_ts",
            "context_start_ts",
            "t",
            "label_end_ts",
            "label_available_ts",
        ):
            assert local_session_date(row[field]).isoformat() == session_date
        index = session_dates.index(session_date)
        if row["role"] == "train":
            assert 0 <= index < 40
        elif row["role"] == "validation":
            assert 41 <= index < 50
        elif row["role"] == "calibration":
            assert 51 <= index < 60
        elif row["role"] == "evaluation":
            assert 61 <= index < 80
        else:  # pragma: no cover - defensive
            raise AssertionError(row["role"])
    # Every asset shares identical role cohorts and decision timestamps.
    by_asset: dict[str, set[tuple[datetime, str]]] = {}
    for row in samples:
        by_asset.setdefault(row["asset_id"], set()).add((row["t"], row["role"]))
    assert by_asset["SYN_A"] == by_asset["SYN_B"]
    # Full sessions leave 31 eligible decisions after context+warmup+labels.
    per_asset_session: dict[tuple[str, str], int] = {}
    for row in samples:
        key = (row["asset_id"], local_session_date(row["t"]).isoformat())
        per_asset_session[key] = per_asset_session.get(key, 0) + 1
    assert set(per_asset_session.values()) == {31}


def test_split_manifest_deterministic_and_sealed_fold_guard(split_store_data) -> None:
    config, store, _ = split_store_data
    first = write_split_samples(
        config, store, fold_id="D1", synthetic=True
    )
    second = write_split_samples(
        config, store, fold_id="D1", synthetic=True
    )
    assert first["split_sha256"] == second["split_sha256"]
    assert first["samples_parquet_sha256"] == second["samples_parquet_sha256"]
    assert first["sample_count"] == 2 * (40 * 31 + 9 * 31 + 9 * 31 + 19 * 31)
    loaded = load_split_samples(config, fold_id="D1", synthetic=True)
    assert loaded["manifest"]["split_sha256"] == first["split_sha256"]
    assert len(loaded["samples"]) == first["sample_count"]
    assert all(row["fold"] == "D1" for row in loaded["samples"])

    with pytest.raises(GateError, match="sealed holdout"):
        build_split_samples(config, store, fold_id="F", synthetic=True)
    with pytest.raises(GateError, match="sealed holdout"):
        write_split_samples(config, store, fold_id="F", synthetic=True)
    with pytest.raises(GateError, match="sealed"):
        load_split_samples(config, fold_id="F", synthetic=True)


def test_label_window_purged_when_future_bar_missing(split_store_data) -> None:
    config, store, session_dates = split_store_data
    # Remove final bar from a training session: last decision would have
    # label_end beyond available bar data and must be purged.
    target_session = session_dates[0]
    times = decision_times(target_session)
    missing_ts = times[-1]
    original = store.read_table(
        "underlying_bars", asset_id="SYN_A", session_date=target_session
    )
    filtered = [row for row in original if row["event_ts"] != missing_ts]
    store.write_table("underlying_bars", filtered, overwrite=True)
    try:
        result = build_split_samples(config, store, fold_id="D1", synthetic=True)
        target_count = sum(
            1
            for row in result["samples"]
            if row["asset_id"] == "SYN_A"
            and local_session_date(row["t"]).isoformat() == target_session
        )
        assert target_count == 30
    finally:
        store.write_table("underlying_bars", original, overwrite=True)
