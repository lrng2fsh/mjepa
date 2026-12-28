from __future__ import annotations

import json
from pathlib import Path

import pytest

from mjepa.config import load_config
from mjepa.exceptions import ConfigError, GateError
from mjepa.real_research import run_real_pilot
from mjepa.research.report import build_development_report
from mjepa.research.walkforward import run_synthetic_walkforward
from tests.conftest import REPO_ROOT


def _real_config(tmp_path: Path) -> Path:
    payload = json.loads(
        (REPO_ROOT / "configs" / "v1.json").read_text(encoding="utf-8")
    )
    payload["mode"] = "real_research"
    payload["data"]["provider"] = "theta_sdk"
    payload["limits"]["allow_real_data"] = True
    payload["limits"]["max_pilot_requests"] = 5000
    payload["limits"]["provider_concurrency"] = 4
    root = tmp_path / "repo"
    config_dir = root / "configs"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "real_research.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    return config_path


def test_real_pilot_rejects_sealed_holdout_and_missing_coverage(
    tmp_path: Path,
) -> None:
    config = load_config(REPO_ROOT / "configs" / "real_research.json")
    with pytest.raises(GateError, match="sealed"):
        run_real_pilot(config, raw_root=tmp_path / "missing", folds="F")
    empty_raw = tmp_path / "empty_raw"
    empty_raw.mkdir()
    with pytest.raises(ConfigError, match="missing raw coverage"):
        run_real_pilot(config, raw_root=empty_raw, folds="D1")


def test_real_walkforward_branch_reads_fold_reports(tmp_path: Path) -> None:
    config = load_config(_real_config(tmp_path))
    out_dir = config.artifact_dir / "real_research"
    out_dir.mkdir(parents=True)
    for fold_id in ("D1", "D2", "D3"):
        report = {
            "schema_version": "1.0",
            "status": "EVALUATED",
            "gate_status": "DEV_PENDING_INDEPENDENT_REVIEW",
            "fold": fold_id,
            "synthetic": False,
            "restricted_data_study": True,
            "scientific_pass": False,
            "sufficient_sample": True,
            "evaluation_day_count": 60,
            "min_eval_sessions": 60,
            "row_counts": {"train": 1000, "calibration": 200, "evaluation": 600},
            "h1_quotes_iv_increment": {
                "relative_improvement": 0.05,
                "ci95_lower_positive": True,
                "meets_min_improvement": True,
            },
            "h2_greek_increment": {
                "relative_improvement": 0.01,
                "ci95_lower_positive": False,
                "meets_min_improvement": False,
            },
            "full_vs_price_only": {
                "relative_improvement": 0.06,
                "ci95_lower_positive": True,
                "meets_min_improvement": True,
            },
            "multiple_comparisons": {},
            "report_hash": "a" * 64,
        }
        (out_dir / f"{fold_id}_evaluation.json").write_text(
            json.dumps(report), encoding="utf-8"
        )
    result = run_synthetic_walkforward(
        config, folds="D1,D2,D3", synthetic=False
    )
    assert result["status"] == "DEV_GATE_MET_PENDING_REVIEW"
    assert result["dev_gate_met"] is True
    assert result["positive_dev_folds"] == 3
    assert result["scientific_pass"] is False
    assert result["synthetic"] is False
    assert result["restricted_data_study"] is True
    assert Path(result["report_path"]).is_file()
    report = build_development_report(config, stage="development")
    assert report["synthetic_only_evidence"] is False
    assert report["status"] == "DEV_GATE_MET_PENDING_REVIEW"
    assert report["sealed_holdout_guard"]["f_accessed"] is False
    assert report["scientific_pass"] is False
    with pytest.raises(GateError, match="sealed"):
        run_synthetic_walkforward(config, folds="D1,F", synthetic=False)
