"""Offline immutable-prediction evaluation and paired baseline comparisons (M04)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import pyarrow.parquet as pq

from ..config import config_raw
from ..exceptions import ConfigError, RightsError
from ..features.labels import load_labels
from ..provenance import atomic_write_json, sha256_file
from ..types import LoadedConfig
from .bootstrap import holm_correction, paired_block_bootstrap
from .metrics import aggregate_daily_asset_equal, interval_coverage, interval_width


def _role_filter(
    prediction_rows: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    role: str = "evaluation",
) -> list[dict[str, Any]]:
    label_map: dict[tuple[str, datetime, int], dict[str, Any]] = {}
    for label in labels:
        decision_ts = label.get("decision_ts")
        if isinstance(decision_ts, datetime):
            label_map[
                (str(label["asset_id"]), decision_ts, int(label["horizon_steps"]))
            ] = label
    joined: list[dict[str, Any]] = []
    for prediction in prediction_rows:
        if str(prediction.get("role")) != role:
            continue
        decision_ts = prediction.get("decision_ts")
        if not isinstance(decision_ts, datetime):
            continue
        key = (
            str(prediction["asset_id"]),
            decision_ts,
            int(prediction["horizon_steps"]),
        )
        label_row = label_map.get(key)
        if label_row is None or not bool(label_row.get("valid")):
            continue
        if label_row.get("Y_H") is None:
            continue
        joined.append(
            {
                **prediction,
                "session_date": label_row.get("session_date"),
                "Y_H": float(label_row["Y_H"]),
                "R_H": label_row.get("R_H"),
                "label_available_ts": label_row.get("label_available_ts"),
            }
        )
    return joined


def evaluate_baselines(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data evaluation requires approved rights and G0 data")
    raw = config_raw(config)
    evaluation_cfg = raw["evaluation"]
    assert isinstance(evaluation_cfg, Mapping)
    baseline_root = config.artifact_dir / f"{fold_id}_baseline_synthetic"
    models_dir = baseline_root / "models"
    if not models_dir.is_dir():
        raise ConfigError(
            f"baseline artifacts not found at {models_dir}; run `train baseline` first"
        )
    labels = load_labels(config, fold_id=fold_id, synthetic=synthetic)
    manifests = sorted(models_dir.glob("*/*/manifest.json"))
    if not manifests:
        raise ConfigError(f"no baseline model manifests under {models_dir}")
    block_length = int(evaluation_cfg["bootstrap_days"])
    resamples = int(evaluation_cfg["bootstrap_resamples"])
    seed = int(evaluation_cfg["bootstrap_seed"])
    min_days = int(evaluation_cfg["min_eval_sessions"])
    model_metrics: list[dict[str, Any]] = []
    daily_by_model: dict[str, dict[str, float]] = {}
    eval_day_counts: list[int] = []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prediction_path = manifest_path.parent / str(manifest["prediction_file"])
        if not prediction_path.is_file():
            raise ConfigError(f"missing prediction file: {prediction_path}")
        prediction_sha = sha256_file(prediction_path)
        if prediction_sha != manifest.get("prediction_sha256"):
            raise ConfigError(f"prediction hash mismatch: {prediction_path}")
        prediction_rows = [dict(row) for row in pq.read_table(prediction_path).to_pylist()]
        joined_eval = _role_filter(prediction_rows, labels, role="evaluation")
        aggregated = aggregate_daily_asset_equal(joined_eval)
        model_id = str(manifest["model_id"])
        variant = str(manifest["variant"])
        key = f"{model_id}:{variant}"
        daily_by_model[key] = {
            str(item["day"]): float(item["loss"]) for item in aggregated["daily"]
        }
        eval_day_counts.append(int(aggregated["day_count"]))
        y_true = [float(row["Y_H"]) for row in joined_eval]
        coverage = interval_coverage(
            y_true,
            [float(row["q10"]) for row in joined_eval],
            [float(row["q90"]) for row in joined_eval],
        )
        width = interval_width(
            [float(row["q10"]) for row in joined_eval],
            [float(row["q90"]) for row in joined_eval],
        )
        model_metrics.append(
            {
                "model_id": model_id,
                "variant": variant,
                "key": key,
                "fold": fold_id,
                "horizon_steps": int(manifest["horizon_steps"]),
                "calibrated": bool(manifest.get("calibration", {}).get("calibrated", False)),
                "calibration_status": (
                    "calibrated"
                    if manifest.get("calibration", {}).get("calibrated", False)
                    else "uncalibrated"
                ),
                "prediction_rows": len(prediction_rows),
                "evaluation_rows": len(joined_eval),
                "loss": aggregated["loss"],
                "day_count": aggregated["day_count"],
                "asset_day_count": aggregated["asset_day_count"],
                "coverage_q10_q90": coverage if joined_eval else None,
                "interval_width_mean": width if joined_eval else None,
                "daily": aggregated["daily"],
                "prediction_sha256": prediction_sha,
                "model_hash": manifest.get("model_hash"),
            }
        )
    reference_key = None
    if "B2_ridge:full" in daily_by_model:
        reference_key = "B2_ridge:full"
    elif "B0:all" in daily_by_model:
        reference_key = "B0:all"
    else:
        reference_key = sorted(daily_by_model)[0] if daily_by_model else None
    comparisons: list[dict[str, Any]] = []
    p_values: dict[str, float] = {}
    if reference_key is not None:
        for key in sorted(daily_by_model):
            if key == reference_key:
                continue
            result = paired_block_bootstrap(
                daily_by_model[reference_key],
                daily_by_model[key],
                block_length=block_length,
                resamples=resamples,
                seed=seed,
                min_days=min_days,
            )
            comparisons.append(
                {
                    "baseline": reference_key,
                    "model": key,
                    **result,
                }
            )
            if result.get("p_value_one_sided") is not None:
                p_values[key] = float(result["p_value_one_sided"])
    holm = holm_correction(p_values) if p_values else {}
    max_eval_days = max(eval_day_counts) if eval_day_counts else 0
    sufficient = max_eval_days >= min_days
    status = "EVALUATED" if sufficient else "INCONCLUSIVE"
    report = {
        "status": status,
        "gate_status": "INCONCLUSIVE" if not sufficient else "DEV_INCONCLUSIVE_PENDING_REVIEW",
        "scientific_pass": False,
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "reference_comparison": reference_key,
        "metrics": model_metrics,
        "comparisons": comparisons,
        "multiple_comparisons": holm,
        "bootstrap": {
            "block_length": block_length,
            "resamples": resamples,
            "seed": seed,
            "min_eval_sessions": min_days,
            "sensitivity_blocks": [5, 10, 20],
        },
        "abstention": {
            "schema": "forecast abstain/reason reporting placeholder",
            "abstain_count": 0,
            "note": "baseline numeric predictions are full-cohort; no selective filtering",
        },
        "insufficient_sample_reason": (
            None
            if sufficient
            else f"evaluation days {max_eval_days} < min_eval_sessions {min_days}; "
            "CI/gate is INCONCLUSIVE, not pass"
        ),
        "notes": [
            "offline target join after immutable predictions written",
            "equal-asset within day then equal-day pinball aggregation",
            "synthetic evidence never satisfies scientific gate",
        ],
    }
    report_path = baseline_root / "evaluation.json"
    report["report_path"] = str(report_path)
    report_sha = atomic_write_json(report_path, report, canonical=True)
    return {
        **report,
        "report_sha256": report_sha,
    }


__all__ = ["evaluate_baselines"]
