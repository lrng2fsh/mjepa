"""Development-stage report from preregistration/rehearsal artifacts (M07)."""

from __future__ import annotations

import json
from typing import Any

from ..exceptions import GateError
from ..provenance import atomic_write_json, canonical_json_sha256
from ..types import LoadedConfig
from .holdout import require_holdout_guard


def build_development_report(
    config: LoadedConfig,
    *,
    stage: str = "development",
) -> dict[str, Any]:
    normalized = str(stage).lower()
    if normalized != "development":
        require_holdout_guard(config)
        raise GateError(
            "final/sealed report requires explicit operator-approved F unlock and freeze"
        )
    research_dir = config.artifact_dir / "research"
    real_path = research_dir / "walkforward_real.json"
    synth_path = research_dir / "walkforward_synthetic.json"
    prereg_path = research_dir / "preregistration_dryrun.json"
    walkforward: dict[str, Any] | None = None
    is_real_walkforward = False
    if real_path.is_file():
        loaded = json.loads(real_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            walkforward = loaded
            is_real_walkforward = True
    elif synth_path.is_file():
        loaded = json.loads(synth_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            walkforward = loaded
    prereg: dict[str, Any] | None = None
    if prereg_path.is_file():
        loaded_prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
        if isinstance(loaded_prereg, dict):
            prereg = loaded_prereg
    if walkforward is None:
        status = "NOT_MATERIALIZED"
        gate_status = "DATA_NOT_MATERIALIZED"
    elif is_real_walkforward:
        status = str(walkforward.get("status", "INCONCLUSIVE"))
        gate_status = str(walkforward.get("gate_status", status))
    else:
        status = "INCONCLUSIVE"
        gate_status = "INCONCLUSIVE"
    if is_real_walkforward:
        assert walkforward is not None
        fold_summaries = []
        for item in walkforward.get("fold_reports", []):
            if not isinstance(item, dict):
                continue
            h1 = item.get("h1_quotes_iv_increment") or {}
            h2 = item.get("h2_greek_increment") or {}
            fold_summaries.append(
                f"{item.get('fold')}: status={item.get('status')}, "
                f"eval_days={item.get('evaluation_day_count')}, "
                f"H1_rel={h1.get('relative_improvement')}, "
                f"H2_rel={h2.get('relative_improvement')}"
            )
        findings = [
            *fold_summaries,
            f"positive dev folds (H1 >=2% and 95% CI lower > 0): "
            f"{walkforward.get('positive_dev_folds')} of "
            f"{len(walkforward.get('fold_reports', []))} "
            f"(required {walkforward.get('min_positive_dev_folds')})",
            "restricted option-derived study; canonical OHLCV/availability and "
            "second-order Greek gaps remain open",
            "sealed holdout F not accessed; scientific_pass false pending independent review",
        ]
        synthetic_only = False
        next_evidence = [
            "independent review of restricted fold evaluations",
            "resolve ADR-002 canonical OHLCV/availability and subscription gaps before G0",
            "explicit operator-approved F freeze/unlock before any sealed-holdout access",
        ]
    else:
        findings = [
            "no real-data G0 evidence; development scientific gates not passed",
            "synthetic D1 baseline report is INCONCLUSIVE (19 evaluation sessions < 60)"
            if walkforward
            else "no synthetic walkforward report present",
            "sealed holdout F not accessed; no champion freeze or unlock requested",
        ]
        synthetic_only = True
        next_evidence = [
            "20-session pilot with >70% overall and >50% per-asset eligible coverage",
            "materialized D1,D2,D3 with >=60 evaluation sessions and frozen preregistration",
            "independent review before any F unlock",
        ]
    report = {
        "schema_version": "1.0",
        "stage": "development",
        "status": status,
        "gate_status": gate_status,
        "scientific_pass": False,
        "synthetic_only_evidence": synthetic_only,
        "real_data_blocked": False,
        "config_sha256": config.sha256,
        "sealed_holdout_guard": {
            "sealed_holdout": str(config.raw["evaluation"]["sealed_holdout"]),  # type: ignore[index]
            "holdout_unlocked": bool(config.raw["evaluation"]["holdout_unlocked"]),  # type: ignore[index]
            "f_accessed": False,
        },
        "walkforward": walkforward,
        "preregistration_dryrun_present": prereg is not None,
        "findings": findings,
        "next_required_evidence": next_evidence,
        "notes": [
            "never invent market results or promote synthetic evidence to G0-G4",
            "negative/inconclusive evidence is preserved",
        ],
    }
    report["report_hash"] = canonical_json_sha256(report)
    out_dir = config.artifact_dir / "research"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "development_report.json"
    atomic_write_json(report_path, report, canonical=True)
    return {
        **report,
        "report_path": str(report_path),
    }


__all__ = ["build_development_report"]
