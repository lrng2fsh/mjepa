"""Structured pre-registration draft and dry-run validation (M07)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ..config import config_raw
from ..exceptions import ConfigError, GateError
from ..provenance import canonical_json_sha256
from ..types import LoadedConfig

HYPOTHESIS_DEFINITIONS: dict[str, dict[str, str]] = {
    "H1": {
        "contrast": "price/volume vs same model plus quotes/IV",
        "primary_outcome": "30m log realized variance quantile pinball loss",
        "falsification": "no reliable improvement >=2% vs matched controls",
    },
    "H2": {
        "contrast": "matched same model raw quotes/IV vs + Greeks",
        "primary_outcome": "same primary loss",
        "falsification": "no improvement after feature/budget match",
    },
    "H3": {
        "contrast": "matched architecture supervised from scratch vs frozen/fine-tuned JEPA",
        "primary_outcome": "same primary loss",
        "falsification": "fails G2 or collapse detector",
    },
}


def _parse_hypotheses(hypothesis: str) -> list[str]:
    text = str(hypothesis).strip().upper()
    if text in {"H1-H3", "H1,H3"}:
        return ["H1", "H2", "H3"] if text == "H1-H3" else ["H1", "H3"]
    values = [item.strip() for item in text.split(",") if item.strip()]
    if not values:
        raise ConfigError("hypothesis selection must not be empty")
    unknown = [item for item in values if item not in HYPOTHESIS_DEFINITIONS]
    if unknown:
        raise ConfigError(f"unknown hypotheses: {unknown}")
    return values


def build_preregistration(
    config: LoadedConfig,
    *,
    hypothesis: str = "H1-H3",
    dry_run: bool = True,
) -> dict[str, Any]:
    raw = config_raw(config)
    evaluation = raw["evaluation"]
    data = raw["data"]
    train = raw["train"]
    limits = raw["limits"]
    assert isinstance(evaluation, Mapping)
    assert isinstance(data, Mapping)
    assert isinstance(train, Mapping)
    assert isinstance(limits, Mapping)
    selected = _parse_hypotheses(hypothesis)
    rights_status = "BLOCKED_REAL_DATA"
    rights_path = config.root / "configs" / "data_rights.json"
    if rights_path.is_file():
        rights = json.loads(rights_path.read_text(encoding="utf-8"))
        if isinstance(rights, Mapping):
            rights_status = str(rights.get("status", rights_status))
    sealed = str(evaluation.get("sealed_holdout", "F"))
    unlock_owner = "operator (no auto-unlock)"
    draft = {
        "schema_version": "1.0",
        "hypothesis_selection": selected,
        "hypotheses": {
            item: {"id": item, **HYPOTHESIS_DEFINITIONS[item]} for item in selected
        },
        "primary_family": ["H1", "H3"],
        "sequential_rule": "assess H1 first; H3 confirmatory only if H1 passes",
        "primary_target": str(evaluation.get("primary_target")),
        "primary_horizon_steps": int(data.get("primary_horizon_steps", 6)),
        "horizons": [int(value) for value in data.get("horizon_steps", [])],
        "quantiles": [float(value) for value in evaluation.get("quantiles", [])],
        "metrics": {
            "primary": "mean quantile pinball at .1/.5/.9; asset-equal within day; day-equal",
            "secondary": [
                "per-horizon pinball",
                "coverage_q10_q90",
                "interval_width",
                "directional_accuracy",
                "Brier/logloss/ECE",
                "per-regime",
                "collapse_audit",
            ],
            "improvement": "rel=(L_baseline-L_model)/L_baseline",
            "bootstrap": {
                "block_length_days": int(evaluation.get("bootstrap_days", 5)),
                "resamples": int(evaluation.get("bootstrap_resamples", 10000)),
                "seed": int(evaluation.get("bootstrap_seed", 7321)),
                "min_eval_sessions": int(evaluation.get("min_eval_sessions", 60)),
            },
        },
        "asset_universe": list(data.get("universe_proposed", [])),
        "observation_dates": {
            "folds": [
                {
                    "id": fold.get("id"),
                    **{
                        role: fold.get(role)
                        for role in (
                            "train",
                            "validation",
                            "calibration",
                            "evaluation",
                        )
                    },
                }
                for fold in evaluation.get("folds", [])
                if isinstance(fold, Mapping)
            ],
            "sealed_holdout": sealed,
            "holdout_unlocked": bool(evaluation.get("holdout_unlocked", False)),
        },
        "source_rights": {
            "status": rights_status,
            "real_data_authorized": rights_status != "BLOCKED_REAL_DATA"
            and bool(raw["limits"]["allow_real_data"]),
            "decision_owner": unlock_owner,
        },
        "fold_design": {
            "chronological": True,
            "purge_boundary_crossing": True,
            "one_session_embargo": int(data.get("validation_embargo_sessions", 1)),
            "sealed_holdout": sealed,
            "frozen_final_test_owner": unlock_owner,
            "config_sha256": config.sha256,
        },
        "baselines_and_arms": [
            "B0 empirical unconditional",
            "B1 persistence",
            "B1 EWMA lambda=.94",
            "B2 ridge",
            "B2 quantile GradientBoosting",
            "B3 same-geometry supervised network",
            "JEPA continuous frozen/fine-tuned",
            "price_only/iv_only/no_greek/full variants",
        ],
        "budget_and_seeds": {
            "seeds": [int(value) for value in train.get("seeds", [])],
            "final_seed": int(train.get("final_seed", 42)),
            "core_trial_cap": int(train.get("core_trial_cap", 12)),
            "approved_spend_usd": float(limits.get("approved_spend_usd", 0)),
            "max_steps": int(train.get("max_steps", 20000)),
            "max_epochs": int(train.get("max_epochs", 30)),
        },
        "gates": {
            "g0_engineering_rights": (
                "20-session pilot + written rights + coverage thresholds; "
                "currently BLOCKED_REAL_DATA"
            ),
            "g1_information": {
                "min_relative_improvement": float(
                    evaluation.get("primary_min_rel_improvement", 0.02)
                ),
                "min_positive_dev_folds": int(
                    evaluation.get("min_positive_dev_folds", 2)
                ),
                "min_eval_sessions": int(evaluation.get("min_eval_sessions", 60)),
            },
            "g2_jepa": "dev >=2%, >0 in 2/3 folds, paired 95% lower bound >0, no collapse",
            "g4_economic": "not started; requires frozen champion and untouched F/new holdout",
        },
        "failure_negative_inconclusive": [
            "n<60 eval days or fewer effective blocks => inconclusive",
            "CI lower bound not positive => no pass",
            "collapse detector triggers => reject candidate",
            "negative or inconclusive results preserved, no retuning on F",
        ],
        "execution_authorized": False,
        "scientific_pass": False,
        "notes": [
            "dry-run proposal only; not an approved final preregistration",
            "real-data execution requires written rights confirmation and operator approval",
            "synthetic rehearsal never satisfies G0/G1/G2/G4",
        ],
    }
    digest = canonical_json_sha256(draft)
    if not dry_run:
        raise GateError(
            "non-dry-run preregistration requires written rights/G0 and explicit operator approval"
        )
    return {
        "status": "DRY_RUN_VALIDATED",
        "dry_run": True,
        "execution_authorized": False,
        "scientific_pass": False,
        "real_data_blocked": rights_status == "BLOCKED_REAL_DATA"
        or not bool(limits.get("allow_real_data", False)),
        "config_sha256": config.sha256,
        "preregistration_hash": digest,
        "preregistration": draft,
        "notes": [
            "no real data, model fitting, holdout lookup or approval occurred",
            "preregistered primary family is H1 then H3 sequential",
        ],
    }


__all__ = ["HYPOTHESIS_DEFINITIONS", "build_preregistration"]
