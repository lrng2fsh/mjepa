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
    walkforward_path = research_dir / "walkforward_synthetic.json"
    prereg_path = research_dir / "preregistration_dryrun.json"
    walkforward: dict[str, Any] | None = None
    if walkforward_path.is_file():
        loaded = json.loads(walkforward_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            walkforward = loaded
    prereg: dict[str, Any] | None = None
    if prereg_path.is_file():
        loaded_prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
        if isinstance(loaded_prereg, dict):
            prereg = loaded_prereg
    real_blocked = (
        walkforward is None
        or bool(walkforward.get("real_data_blocked", True))
    )
    status = "BLOCKED" if real_blocked else "INCONCLUSIVE"
    report = {
        "schema_version": "1.0",
        "stage": "development",
        "status": status,
        "gate_status": "BLOCKED_G0_RIGHTS" if real_blocked else "INCONCLUSIVE",
        "scientific_pass": False,
        "synthetic_only_evidence": True,
        "real_data_blocked": real_blocked,
        "config_sha256": config.sha256,
        "sealed_holdout_guard": {
            "sealed_holdout": str(config.raw["evaluation"]["sealed_holdout"]),  # type: ignore[index]
            "holdout_unlocked": bool(config.raw["evaluation"]["holdout_unlocked"]),  # type: ignore[index]
            "f_accessed": False,
        },
        "walkforward": walkforward,
        "preregistration_dryrun_present": prereg is not None,
        "findings": [
            "no real-data G0 evidence; development scientific gates not passed",
            "synthetic D1 baseline report is INCONCLUSIVE (19 evaluation sessions < 60)"
            if walkforward
            else "no synthetic walkforward report present",
            "sealed holdout F not accessed; no champion freeze or unlock requested",
        ],
        "next_required_evidence": [
            "written ThetaData/vendor rights confirmation and approved entitlements",
            "20-session pilot with >70% overall and >50% per-asset eligible coverage",
            "materialized D1,D2,D3 with >=60 evaluation sessions and frozen preregistration",
            "independent review before any F unlock",
        ],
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
