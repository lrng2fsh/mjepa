from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from mjepa import cli
from mjepa.config import load_config
from mjepa.data.audit import run_audit
from mjepa.data.ingest import (
    canonical_store_for_config,
    ingest_synthetic,
    plan_ingest,
)
from mjepa.data.schemas import TABLE_SCHEMAS
from mjepa.data.splits import load_split_samples, write_split_samples
from mjepa.data.store import CanonicalStore, deduplicate_table_rows
from mjepa.exceptions import ArtifactError, BudgetError
from mjepa.provenance import canonical_json_text
from mjepa.synthetic import generate_synthetic_fixture
from mjepa.types import LoadedConfig
from tests.conftest import write_config_json


def _config_copy_for_data(root: Path, config_path: Path) -> Path:
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    target = root / "configs" / "v1.json"
    write_config_json(target, payload)
    return target


def test_synthetic_ingest_audit_splits_pipeline(tmp_config: Path) -> None:
    config = load_config(tmp_config)
    generated = generate_synthetic_fixture(config, sessions=3, seed=42, mode="signal")
    plan = plan_ingest(config, provider="synthetic")
    assert plan["dry_run"] is True
    assert plan["within_quota"] is True
    assert plan["raw_row_counts"]["underlying_bars.jsonl"] == 702
    assert all(
        item["hash_matches_manifest"] is True
        for item in plan["raw_files"].values()
        if item["exists"]
    )

    first = ingest_synthetic(config)
    manifest_path = Path(first["dataset_manifest_path"])
    manifest_bytes_first = manifest_path.read_bytes()
    assert first["synthetic"] is True
    assert first["rights_scope_id"] == "synthetic-local"
    assert manifest_path.is_file()
    assert generated.manifest_path.is_file()
    assert first["canonical_row_counts"]["underlying_bars"] == 702
    assert first["canonical_row_counts"]["option_quotes"] > 0
    assert first["canonical_row_counts"]["option_greeks"] > 0
    assert first["canonical_row_counts"]["open_interest"] > 0
    assert first["canonical_row_counts"]["instruments"] > 0
    assert first["quarantine_rows"] > 0

    second = ingest_synthetic(config)
    assert second["dataset_manifest"]["dataset_sha256"] == first["dataset_manifest"][
        "dataset_sha256"
    ]
    assert manifest_path.read_bytes() == manifest_bytes_first
    assert second["canonical_row_counts"] == first["canonical_row_counts"]

    store = canonical_store_for_config(config, provider="synthetic", synthetic=True)
    bars_arrow = store.read_arrow_table("underlying_bars")
    assert bars_arrow.schema.field("event_ts").type == pa.timestamp("us", tz="UTC")
    assert bars_arrow.schema.field("quality_flags").type == pa.uint32()
    assert bars_arrow.schema.field("close").type == pa.float64()
    instruments = store.read_arrow_table("instruments")
    assert instruments.schema.field("strike_mills").type == pa.int64()
    assert instruments.schema.field("multiplier").type == pa.int32()
    assert "quarantine" in {
        manifest["table"] for manifest in store.list_partitions()
    } or first["quarantine_rows"] > 0
    assert all(TABLE_SCHEMAS[name].metadata is not None for name in TABLE_SCHEMAS)

    audit = run_audit(store, config, build_snapshots=True, write_report=True)
    assert audit["status"] == "ok"
    assert audit["provider"] == "synthetic"
    assert audit["synthetic"] is True
    assert audit["partition_integrity"]["all_ok"] is True
    assert audit["validity"]["scope_enforced"] is True
    expected = audit["expected_vs_valid"]
    assert (
        expected["underlying_bars"]["canonical"]
        == expected["underlying_bars"]["expected_raw"]
        == 702
    )
    assert expected["option_quotes"]["canonical"] < expected["option_quotes"]["expected_raw"]
    assert expected["option_quotes"]["quarantined"] > 0
    assert audit["quarantine"]["by_reason"]
    assert "option_quotes:crossed_quote" in audit["quarantine"]["by_reason"]
    assert "option_quotes:missing_quote" in audit["quarantine"]["by_reason"]
    assert audit["snapshot_manifests"]["row_count"] == 3 * 3 * 78
    assert audit["snapshot_manifests"]["validity_fraction"] == 1.0
    assert audit["latency_assumptions"]["max_quote_age_seconds"] == 300
    assert Path(audit["report_path"]).is_file()
    assert set(audit["coverage_by_asset"]) == {"SYN_A", "SYN_B", "SYN_C"}
    assert len(audit["coverage_by_asset_day"]) == 9

    split = write_split_samples(config, store, fold_id="D1", synthetic=True)
    assert split["sample_count"] == 279
    assert split["role_counts"] == {
        "train": 279,
        "validation": 0,
        "calibration": 0,
        "evaluation": 0,
    }
    assert Path(split["manifest_path"]).is_file()
    loaded = load_split_samples(config, fold_id="D1", synthetic=True)
    assert len(loaded["samples"]) == 279


def test_cli_data_and_splits_commands(tmp_config: Path, capsys) -> None:
    config = load_config(tmp_config)
    generate_synthetic_fixture(config, sessions=1, seed=42, mode="signal")
    assert cli.main(
        ["data", "ingest", "--config", str(tmp_config), "--provider", "synthetic", "--dry-run"]
    ) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["dry_run"] is True
    assert dry["within_quota"] is True
    assert cli.main(
        ["data", "ingest", "--config", str(tmp_config), "--provider", "synthetic"]
    ) == 0
    ingested = json.loads(capsys.readouterr().out)
    assert ingested["status"] == "ingested"
    assert ingested["synthetic"] is True
    assert ingested["dataset_sha256"]
    assert cli.main(["data", "audit", "--config", str(tmp_config)]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["status"] == "ok"
    assert audit["tables"]["underlying_bars"]["row_count"] == 234
    assert cli.main(
        ["splits", "build", "--config", str(tmp_config), "--fold", "D1", "--synthetic"]
    ) == 0
    split = json.loads(capsys.readouterr().out)
    assert split["status"] == "built"
    assert split["sample_count"] == 93
    assert cli.main(
        ["splits", "build", "--config", str(tmp_config), "--fold", "F", "--synthetic"]
    ) == 3
    assert "error" in capsys.readouterr().err

    assert cli.main(
        ["features", "build", "--config", str(tmp_config), "--fold", "D1", "--synthetic"]
    ) == 0
    features = json.loads(capsys.readouterr().out)
    assert features["status"] == "built"
    assert features["feature_version"] == "surface-v1"
    assert features["counts"]["snapshots"] == 3 * 78
    assert features["counts"]["fold_asset_sessions"] == 3
    assert features["scaler_hash"]
    assert features["feature_sha256"]
    assert cli.main(["features", "audit", "--config", str(tmp_config), "--fold", "D1"]) == 0
    feature_audit = json.loads(capsys.readouterr().out)
    assert feature_audit["status"] == "ok"
    assert feature_audit["all_hashes_ok"] is True
    assert feature_audit["files_checked"] == 3
    assert feature_audit["scaler_verified"] is True
    assert feature_audit["no_future_in_scaler_fit"] is True
    feature_dir = config.data_dir / "features" / "D1_synthetic" / "data" / "SYN_A"
    with np.load(feature_dir / "2024-01-02.npz", allow_pickle=False) as archive:
        assert archive["surface"].shape == (78, 2, 16, 8, 16)
        assert archive["surface_mask"].shape == (78, 2, 16, 8, 16)
        assert archive["context"].shape == (78, 12)
        assert archive["context_mask"].shape == (78, 12)
        assert np.all(archive["surface"][~archive["surface_mask"]] == 0.0)


def test_corrupt_raw_rows_are_quarantined_and_manifest_mismatch_recorded(
    tmp_config: Path, tmp_path: Path
) -> None:
    config = load_config(tmp_config)
    generate_synthetic_fixture(config, sessions=1, seed=42, mode="signal")
    corrupt_root = tmp_path / "corrupt_repo"
    corrupt_config_path = _config_copy_for_data(corrupt_root, tmp_config)
    shutil.copytree(config.data_dir / "synthetic", corrupt_root / "data" / "synthetic")
    options_path = corrupt_root / "data" / "synthetic" / "option_quotes.jsonl"
    bars_path = corrupt_root / "data" / "synthetic" / "underlying_bars.jsonl"
    with options_path.open("a", encoding="utf-8") as handle:
        handle.write("{not valid json\n")
    last_bar_line = bars_path.read_text(encoding="utf-8").splitlines()[-1]
    last_bar = json.loads(last_bar_line)
    last_bar["event_ts"] = "2024-01-02T19:00:00Z"
    last_bar["available_ts"] = "2024-01-02T19:00:00Z"
    last_bar["ingest_ts"] = "2024-01-02T19:00:00Z"
    last_bar["bar_end_ts"] = "2024-01-02T19:00:00Z"
    last_bar["bar_start_ts"] = "2024-01-02T18:55:00Z"
    with bars_path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json_text(last_bar) + "\n")
    corrupt_config = load_config(corrupt_config_path)
    corrupt_plan = plan_ingest(corrupt_config)
    assert corrupt_plan["raw_files"]["option_quotes.jsonl"]["hash_matches_manifest"] is False
    result = ingest_synthetic(corrupt_config)
    assert result["dataset_manifest"]["ingest_plan"][
        "all_raw_hashes_match_manifest"
    ] is False
    store = canonical_store_for_config(corrupt_config, provider="synthetic", synthetic=True)
    quarantine = store.read_table("quarantine")
    reasons = {(row["source_table"], row["reason"]) for row in quarantine}
    assert ("underlying_bars", "out_of_order_timestamp") in reasons
    assert ("option_quotes", "invalid_json") in reasons
    assert result["canonical_row_counts"]["underlying_bars"] == 234


def test_ingest_quota_blocks_before_writing(tmp_config: Path, tmp_path: Path) -> None:
    config = load_config(tmp_config)
    generate_synthetic_fixture(config, sessions=1, seed=42, mode="signal")
    raw = json.loads(json.dumps(config.raw))
    raw["limits"]["max_disk_gb_decimal"] = 0.000000001
    limited = LoadedConfig(
        path=config.path,
        root=config.root,
        raw=raw,
        sha256=config.sha256,
        data_dir=config.data_dir,
        artifact_dir=tmp_path / "artifacts",
    )
    plan = plan_ingest(limited)
    assert plan["within_quota"] is False
    with pytest.raises(BudgetError, match="disk"):
        ingest_synthetic(limited)
    assert not (config.data_dir / "canonical").exists()


def test_duplicate_conflict_goes_to_quarantine_not_last_write_wins() -> None:
    base = {
        "source_id": "synthetic",
        "schema_version": "1.0.0",
        "source_revision": "synthetic-v1",
        "event_ts": "2024-01-02T14:35:00Z",
        "available_ts": "2024-01-02T14:35:00Z",
        "ingest_ts": "2024-01-02T14:35:00Z",
        "ingest_batch_id": "batch",
        "quality_flags": 0,
        "instrument_id": "SYN_A",
        "asset_id": "SYN_A",
        "session_date": "2024-01-02",
        "sequence": 0,
        "bid": 1.0,
        "ask": 1.1,
        "bid_size": 1,
        "ask_size": 2,
        "quote_event_ts": "2024-01-02T14:35:00Z",
        "quote_condition": 0,
        "sampling_interval": 300,
    }
    rows = [dict(base), {**base, "bid": 9.9}]
    unique, quarantine, duplicates = deduplicate_table_rows("option_quotes", rows)
    assert len(unique) == 1
    assert unique[0]["bid"] == 1.0
    assert len(quarantine) == 1
    assert quarantine[0]["reason"] == "duplicate_key_conflict"
    assert duplicates == 0
    duplicate, conflicts, dup_count = deduplicate_table_rows(
        "option_quotes", [dict(base), dict(base)]
    )
    assert len(duplicate) == 1
    assert conflicts == []
    assert dup_count == 1


def test_store_immutable_partition_conflict(tmp_path: Path) -> None:
    store = CanonicalStore(
        tmp_path,
        provider="synthetic",
        synthetic=True,
        rights_scope_id="synthetic-local",
    )
    bar = {
        "source_id": "synthetic",
        "schema_version": "1.0.0",
        "source_revision": "synthetic-v1",
        "event_ts": "2024-01-02T14:35:00Z",
        "available_ts": "2024-01-02T14:35:00Z",
        "ingest_ts": "2024-01-02T14:35:00Z",
        "ingest_batch_id": "batch",
        "quality_flags": 0,
        "instrument_id": "SYN_A",
        "asset_id": "SYN_A",
        "session_date": "2024-01-02",
        "bar_start_ts": "2024-01-02T14:30:00Z",
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 100,
        "adjusted_flag": False,
        "interval_seconds": 300,
        "known_split_factor": None,
        "known_dividend_reference": None,
    }
    from mjepa.data.schemas import parse_utc, with_record_hash

    canonical = {
        **bar,
        "event_ts": parse_utc(bar["event_ts"]),
        "available_ts": parse_utc(bar["available_ts"]),
        "ingest_ts": parse_utc(bar["ingest_ts"]),
        "bar_start_ts": parse_utc(bar["bar_start_ts"]),
    }
    canonical = with_record_hash(canonical)
    store.write_table("underlying_bars", [canonical])
    store.write_table("underlying_bars", [canonical])  # idempotent

    changed = dict(canonical)
    changed["close"] = 101.0
    changed["record_hash"] = ""
    from mjepa.data.schemas import with_record_hash as _with_hash

    changed = _with_hash(changed)
    with pytest.raises(ArtifactError, match="immutable partition"):
        store.write_table("underlying_bars", [changed])
