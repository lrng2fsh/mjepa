from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import REPO_ROOT

from mjepa.config import load_config
from mjepa.data.splits import load_split_samples
from mjepa.exceptions import BudgetError, ConfigError, GateError
from mjepa.research.expansion import propose_expansion
from mjepa.research.holdout import require_holdout_guard
from mjepa.research.preregistration import build_preregistration
from mjepa.research.report import build_development_report
from mjepa.research.trials import load_trial_ledger, record_trial
from mjepa.research.walkforward import run_synthetic_walkforward


def test_sealed_holdout_fold_refused_by_guard_and_loader() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    assert require_holdout_guard(config, "D1")["allowed"] is True
    with pytest.raises(GateError, match="sealed"):
        require_holdout_guard(config, "F")
    with pytest.raises(GateError, match="sealed"):
        load_split_samples(config, fold_id="F", synthetic=True)
    with pytest.raises(GateError, match="sealed"):
        load_split_samples(config, fold_id="F", synthetic=True, allow_sealed=False)
    with pytest.raises(GateError, match="sealed"):
        run_synthetic_walkforward(config, folds="D1,F", synthetic=True)
    with pytest.raises(GateError, match="unlock"):
        build_development_report(config, stage="final")


def test_preregistration_dry_run_fail_closed() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    result = build_preregistration(config, hypothesis="H1-H3", dry_run=True)
    assert result["status"] == "DRY_RUN_VALIDATED"
    assert result["dry_run"] is True
    assert result["execution_authorized"] is False
    assert result["scientific_pass"] is False
    assert result["real_data_blocked"] is False
    assert result["preregistration"]["primary_family"] == ["H1", "H3"]
    assert set(result["preregistration"]["hypotheses"]) == {"H1", "H2", "H3"}
    assert result["preregistration"]["source_rights"]["status"] == "NOT_ENFORCED"
    assert (
        result["preregistration"]["observation_dates"]["sealed_holdout"] == "F"
    )
    assert len(result["preregistration_hash"]) == 64
    with pytest.raises(GateError, match="G0 data validation"):
        build_preregistration(config, hypothesis="H1-H3", dry_run=False)
    with pytest.raises(ConfigError, match="unknown hypotheses"):
        build_preregistration(config, hypothesis="H99", dry_run=True)


def test_synthetic_walkforward_reports_blocked_without_inventing_folds(
    tmp_config: Path,
) -> None:
    config = load_config(tmp_config)
    result = run_synthetic_walkforward(
        config, folds="D1,D2,D3", synthetic=True
    )
    assert result["status"] == "BLOCKED"
    assert result["gate_status"] == "SYNTHETIC_REHEARSAL_INCOMPLETE"
    assert result["scientific_pass"] is False
    assert result["real_data_blocked"] is False
    assert result["all_folds_materialized"] is False
    assert all(
        fold["status"] == "NOT_MATERIALIZED" and fold["scientific_pass"] is False
        for fold in result["fold_reports"]
    )
    assert Path(result["report_path"]).is_file()
    assert result["trial_ledger"]["duplicate"] is False
    # A duplicate rehearsal does not consume trial-cap budget or append twice.
    again = run_synthetic_walkforward(config, folds="D1,D2,D3", synthetic=True)
    assert again["trial_ledger"]["duplicate"] is True
    assert again["trial_ledger"]["entry_count"] == 1
    report = build_development_report(config, stage="development")
    assert report["status"] == "INCONCLUSIVE"
    assert report["scientific_pass"] is False
    assert report["sealed_holdout_guard"]["f_accessed"] is False


def test_m15_expansion_proposal_is_dry_run_only() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    proposal = propose_expansion(config, hypothesis="expansion", dry_run=True)
    assert proposal["status"] == "DRY_RUN_ONLY"
    assert proposal["dry_run"] is True
    assert proposal["execution_authorized"] is False
    assert proposal["scientific_pass"] is False
    assert proposal["real_data_blocked"] is False
    assert proposal["proposal"]["budget"]["external_calls"] is False
    assert len(proposal["proposal_hash"]) == 64
    with pytest.raises(GateError, match="positive untouched"):
        propose_expansion(config, hypothesis="expansion", dry_run=False)
    with pytest.raises(ConfigError, match="unsupported"):
        propose_expansion(config, hypothesis="other", dry_run=True)


def test_trial_ledger_append_only_duplicate_and_cap(tmp_path: Path) -> None:
    ledger_file = tmp_path / "trial_ledger.json"
    first = record_trial(
        ledger_file,
        {"trial_id": "run-1", "stage": "rehearsal", "status": "blocked"},
        trial_cap=2,
    )
    assert first["duplicate"] is False
    assert first["entry_count"] == 1
    duplicate = record_trial(
        ledger_file,
        {"trial_id": "run-1", "stage": "rehearsal", "status": "changed"},
        trial_cap=2,
    )
    assert duplicate["duplicate"] is True
    assert duplicate["entry"]["status"] == "blocked"
    second = record_trial(ledger_file, {"trial_id": "run-2"}, trial_cap=2)
    assert second["entry_count"] == 2
    with pytest.raises(BudgetError, match="trial cap"):
        record_trial(ledger_file, {"trial_id": "run-3"}, trial_cap=2)
    loaded = load_trial_ledger(ledger_file)
    assert loaded["entry_count"] == 2
    assert [entry["trial_id"] for entry in loaded["entries"]] == ["run-1", "run-2"]
