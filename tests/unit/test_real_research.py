from __future__ import annotations

import json
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from mjepa.config import load_config
from mjepa.exceptions import ConfigError, GateError
from mjepa.provenance import canonical_json_sha256
from mjepa.real_research import (
    _code_revision,
    _comparison_gate_fields,
    _sessions_for_fold,
    build_real_pilot_rows,
    run_real_pilot,
)
from mjepa.research.report import build_development_report
from mjepa.research.walkforward import run_synthetic_walkforward
from tests.conftest import REPO_ROOT


def test_real_evaluation_requires_clean_git_revision(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.name", "Research Test")
    git("config", "user.email", "research-test@example.invalid")
    source = tmp_path / "model.py"
    source.write_text("version = 1\n", encoding="utf-8")
    git("add", "model.py")
    git("commit", "-m", "initial")
    assert len(_code_revision(tmp_path)) == 40
    source.write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="clean tracked Git worktree"):
        _code_revision(tmp_path)


def test_exploratory_comparison_cannot_pass_primary_gate() -> None:
    primary_key = "ridge_h1"
    comparison = {
        "comparison_role": "exploratory",
        "model": "gbr_no_greek",
        "mean_relative_improvement": 0.1,
        "ci95_lower_positive": True,
        "p_value_one_sided": 0.001,
        "exploratory_holm_adjusted_p_value": 0.2,
        "inconclusive": False,
    }
    evaluation = {"gbr_no_greek": {"calibration_status": "calibrated"}}
    fields = _comparison_gate_fields(
        "gbr_h1", primary_key, comparison, evaluation, sufficient=True, min_rel=0.02
    )
    assert fields["statistically_significant_0_05"] is False
    assert fields["meets_exploratory_reference_thresholds"] is False
    assert fields["passes_primary_gate"] is False
    comparison["exploratory_holm_adjusted_p_value"] = 0.01
    fields = _comparison_gate_fields(
        "gbr_h1", primary_key, comparison, evaluation, sufficient=True, min_rel=0.02
    )
    assert fields["meets_exploratory_reference_thresholds"] is True
    assert fields["passes_primary_gate"] is False
    comparison["comparison_role"] = "primary_h1"
    fields = _comparison_gate_fields(
        primary_key, primary_key, comparison, evaluation, sufficient=True, min_rel=0.02
    )
    assert fields["passes_primary_gate"] is True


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


def test_sessions_for_fold_applies_configured_embargo() -> None:
    fold = {
        "train": ["2024-01-02", "2024-06-29"],
        "validation": ["2024-07-01", "2024-08-01"],
        "calibration": ["2024-08-01", "2024-09-01"],
        "evaluation": ["2024-09-03", "2024-10-01"],
    }
    sessions = ["2024-01-02", "2024-06-28", "2024-07-01", "2024-07-31"]
    roles = _sessions_for_fold(fold, sessions, embargo=1)
    assert roles["train"] == ["2024-01-02", "2024-06-28"]
    assert roles["validation"] == ["2024-07-31"]
    roles_two = _sessions_for_fold(fold, sessions, embargo=2)
    assert roles_two["validation"] == []
    assert roles["calibration"] == [] and roles["evaluation"] == []


def _write_mini_greeks(
    raw_root: Path, session: str, contracts: list[tuple[str, float]]
) -> None:
    day_dir = raw_root / session
    day_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(f"{session} 09:30:00", tz="America/New_York").tz_convert("UTC")
    stamps = [start + pd.Timedelta(minutes=5 * step) for step in range(79)]
    rows = []
    oi_rows = []
    for expiration, iv in contracts:
        for index, stamp in enumerate(stamps):
            # Deliberate post-close jump for the early-close test.
            spot = 100.0 + 0.01 * index if index <= 42 else 100.0 + 50.0
            rows.append(
                {
                    "symbol": "SPY",
                    "expiration": expiration,
                    "strike": 100.0,
                    "right": "CALL",
                    "timestamp": stamp.isoformat(),
                    "bid": 1.0,
                    "ask": 1.1,
                    "delta": 0.5,
                    "theta": -0.05,
                    "vega": 0.2,
                    "rho": 0.01,
                    "implied_vol": iv,
                    "underlying_timestamp": stamp.isoformat(),
                    "underlying_price": float(spot),
                }
            )
        oi_rows.append(
            {
                "symbol": "SPY",
                "expiration": expiration,
                "strike": 100.0,
                "right": "CALL",
                "timestamp": start.isoformat(),
                "open_interest": 100,
            }
        )
    pd.DataFrame(rows).to_csv(
        day_dir / "SPY_greeks.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame(oi_rows).to_csv(
        day_dir / "SPY_open_interest.csv.gz", index=False, compression="gzip"
    )


def test_real_rows_filter_early_close_and_session_expiration(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    # 2024-07-03 is an XNYS early close (13:00 ET).
    _write_mini_greeks(
        raw_root,
        "2024-07-03",
        [("2024-07-03", 0.99), ("2024-07-05", 0.20)],
    )
    rows = build_real_pilot_rows(
        raw_root, "SPY", "2024-07-03", exclude_session_expiration=True
    )
    assert len(rows) == 25
    latest = max(row["decision_ts"] for row in rows).astimezone(
        ZoneInfo("America/New_York")
    )
    assert latest.hour < 13 or (latest.hour == 12 and latest.minute <= 30)
    assert all(abs(row["features"]["iv_median"] - 0.20) < 1e-12 for row in rows)
    with_expiry = build_real_pilot_rows(
        raw_root, "SPY", "2024-07-03", exclude_session_expiration=False
    )
    assert len(with_expiry) == 25
    assert any(row["features"]["n_contracts"] == 2.0 for row in with_expiry)


def _write_fake_fold_report(
    out_dir: Path, fold_id: str, config_sha256: str
) -> None:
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
        "config_sha256": config_sha256,
        "split_sha256": "b" * 64,
        "embargo_sessions": 1,
        "h1_quotes_iv_increment": {
            "relative_improvement": 0.05,
            "ci95_lower_positive": True,
            "p_value_one_sided": 0.01,
            "statistically_significant_0_05": True,
            "meets_min_improvement": True,
            "passes_primary_gate": True,
        },
        "h2_greek_increment": {
            "relative_improvement": 0.01,
            "ci95_lower_positive": False,
            "meets_min_improvement": False,
            "passes_primary_gate": False,
        },
        "full_vs_price_only": {
            "relative_improvement": 0.06,
            "ci95_lower_positive": True,
            "meets_min_improvement": True,
            "passes_primary_gate": True,
        },
        "multiple_comparisons": {},
        "calibration_primary": {},
        "uncalibrated_models": [],
        "b1_persistence_beats_b2_full": True,
        "b1_ewma_beats_b2_full": True,
        "code_revision": "c" * 40,
        "generated_at_utc": "2026-12-28T00:00:00+00:00",
    }
    report["report_hash"] = canonical_json_sha256(report)
    (out_dir / f"{fold_id}_evaluation.json").write_text(
        json.dumps(report), encoding="utf-8"
    )


def test_real_walkforward_branch_reads_fold_reports(tmp_path: Path) -> None:
    config = load_config(_real_config(tmp_path))
    out_dir = config.artifact_dir / "real_research"
    out_dir.mkdir(parents=True)
    for fold_id in ("D1", "D2", "D3"):
        _write_fake_fold_report(out_dir, fold_id, config.sha256)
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
    # Tampering with a fold report must fail closed.
    path = out_dir / "D1_evaluation.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["status"] = "EVALUATED_TAMPERED"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="hash mismatch"):
        run_synthetic_walkforward(config, folds="D1,D2,D3", synthetic=False)
