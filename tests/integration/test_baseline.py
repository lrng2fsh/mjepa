from __future__ import annotations

import json
from pathlib import Path

from mjepa import cli
from mjepa.config import load_config
from mjepa.data.ingest import canonical_store_for_config, ingest_synthetic
from mjepa.data.splits import write_split_samples
from mjepa.evaluation.walkforward import evaluate_baselines
from mjepa.features.dataset import build_features
from mjepa.features.labels import build_labels
from mjepa.models.baselines import train_baselines
from mjepa.synthetic import generate_synthetic_fixture
from tests.conftest import write_config_with_mutation


def test_labels_baselines_and_offline_evaluation_smoke(tmp_path: Path) -> None:
    config_path = write_config_with_mutation(tmp_path, lambda c: None)
    config = load_config(config_path)
    generate_synthetic_fixture(config, sessions=1, seed=42, mode="signal")
    ingest_synthetic(config)
    store = canonical_store_for_config(config, provider="synthetic", synthetic=True)
    write_split_samples(config, store, fold_id="D1", synthetic=True)
    build_features(config, fold_id="D1", synthetic=True)
    labels = build_labels(config, fold_id="D1", synthetic=True)
    assert labels["status"] == "built"
    assert labels["row_count"] > 0
    assert labels["valid_row_count"] > 0
    assert labels["horizons"] == [1, 3, 6, 12]
    assert labels["primary_horizon_steps"] == 6

    trained = train_baselines(
        config, fold_id="D1", models="all", synthetic=True
    )
    assert trained["status"] == "trained"
    model_keys = {(item["model_id"], item["variant"]) for item in trained["models"]}
    assert ("B0", "all") in model_keys
    assert ("B1_persistence", "all") in model_keys
    assert ("B1_ewma", "all") in model_keys
    assert ("B2_ridge", "full") in model_keys
    assert ("B2_gbt", "price_only") in model_keys
    assert len(trained["models"]) == 11
    for item in trained["models"]:
        assert item["prediction_rows"] == trained["dataset"]["sample_count"]
        assert len(item["prediction_sha256"]) == 64
    # Reproducible deterministic second run gives same prediction hashes.
    again = train_baselines(config, fold_id="D1", models="all", synthetic=True)
    assert {item["prediction_sha256"] for item in again["models"]} == {
        item["prediction_sha256"] for item in trained["models"]
    }
    # Predictions are immutable artifacts containing no actual target columns.
    manifest = json.loads(Path(trained["models"][0]["manifest_path"]).read_text(encoding="utf-8"))
    assert "Y_H" not in manifest
    import pyarrow.parquet as pq

    table = pq.read_table(trained["models"][0]["prediction_path"])
    assert "Y_H" not in table.column_names
    assert "R_H" not in table.column_names
    assert "q10" in table.column_names and "q90" in table.column_names
    finite = table.to_pylist()
    assert all(
        row["q10"] <= row["q50"] <= row["q90"]
        and all(
            value == value and abs(value) < 1e300
            for value in (row["q10"], row["q50"], row["q90"])
        )
        for row in finite
    )

    report = evaluate_baselines(config, fold_id="D1", synthetic=True)
    assert report["status"] == "INCONCLUSIVE"
    assert report["scientific_pass"] is False
    assert report["fold"] == "D1"
    assert report["synthetic"] is True
    assert len(report["metrics"]) == 11
    assert Path(report["report_path"]).is_file()
    # No evaluation-role samples in 1-session smoke, so metrics are absent but not invented.
    assert all(item["evaluation_rows"] == 0 for item in report["metrics"])


def test_cli_m04_commands_and_sealed_fold_guard(tmp_config: Path, capsys) -> None:
    config = load_config(tmp_config)
    generate_synthetic_fixture(config, sessions=1, seed=42, mode="signal")
    ingest_synthetic(config)
    store = canonical_store_for_config(config, provider="synthetic", synthetic=True)
    write_split_samples(config, store, fold_id="D1", synthetic=True)
    build_features(config, fold_id="D1", synthetic=True)
    assert (
        cli.main(
            [
                "labels",
                "build",
                "--config",
                str(tmp_config),
                "--fold",
                "D1",
                "--synthetic",
            ]
        )
        == 0
    )
    labels_out = json.loads(capsys.readouterr().out)
    assert labels_out["status"] == "built"
    assert cli.main(
        [
            "train",
            "baseline",
            "--config",
            str(tmp_config),
            "--fold",
            "D1",
            "--synthetic",
            "--model",
            "all",
        ]
    ) == 0
    trained_out = json.loads(capsys.readouterr().out)
    assert trained_out["status"] == "trained"
    assert cli.main(["evaluate", "--config", str(tmp_config), "--fold", "D1", "--synthetic"]) == 0
    evaluated = json.loads(capsys.readouterr().out)
    assert evaluated["status"] == "INCONCLUSIVE"
    assert evaluated["scientific_pass"] is False
    assert (
        cli.main(
            [
                "labels",
                "build",
                "--config",
                str(tmp_config),
                "--fold",
                "F",
                "--synthetic",
            ]
        )
        == 3
    )
    assert "error" in capsys.readouterr().err
