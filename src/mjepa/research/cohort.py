"""Paired daily cohort comparisons and sequential primary-family gates (M07)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..evaluation.bootstrap import paired_block_bootstrap
from ..provenance import canonical_json_sha256


def paired_cohort_comparison(
    baseline_daily: Mapping[str, float],
    model_daily: Mapping[str, float],
    *,
    block_length: int = 5,
    resamples: int = 10000,
    seed: int = 7321,
    min_days: int = 60,
    confidence: float = 0.95,
    min_relative_improvement: float = 0.02,
) -> dict[str, Any]:
    """Compare exact common daily vectors; never remove losing cases."""

    baseline_days = set(baseline_daily)
    model_days = set(model_daily)
    common_days = sorted(baseline_days & model_days)
    for label, source in (("baseline", baseline_daily), ("model", model_daily)):
        for day in common_days:
            value = float(source[day])
            if not np.isfinite(value):
                raise ValueError(f"non-finite {label} daily loss for {day}")
    baseline = np.asarray(
        [float(baseline_daily[day]) for day in common_days], dtype=np.float64
    )
    model = np.asarray(
        [float(model_daily[day]) for day in common_days], dtype=np.float64
    )
    bootstrap = paired_block_bootstrap(
        {day: baseline_daily[day] for day in common_days},
        {day: model_daily[day] for day in common_days},
        block_length=block_length,
        resamples=resamples,
        seed=seed,
        min_days=min_days,
        confidence=confidence,
    )
    mean_relative = bootstrap.get("mean_relative_improvement")
    days_hash = canonical_json_sha256(
        {
            "days": common_days,
            "baseline": [float(value) for value in baseline],
            "model": [float(value) for value in model],
        }
    )
    return {
        "common_days": common_days,
        "n_baseline_days": len(baseline_days),
        "n_model_days": len(model_days),
        "n_common_days": len(common_days),
        "excluded_baseline_days": sorted(baseline_days - model_days),
        "excluded_model_days": sorted(model_days - baseline_days),
        "common_only": True,
        "losing_cases_preserved": True,
        "baseline_mean": float(np.mean(baseline)) if baseline.size else None,
        "model_mean": float(np.mean(model)) if model.size else None,
        "paired_daily_sha256": days_hash,
        "bootstrap": bootstrap,
        "passes_improvement_threshold": bool(
            mean_relative is not None
            and float(mean_relative) >= float(min_relative_improvement)
            and bootstrap.get("ci95_lower_positive") is True
            and not bool(bootstrap.get("inconclusive"))
        ),
        "min_relative_improvement": float(min_relative_improvement),
    }


def sequential_gate_h1_h3(
    h1: Mapping[str, Any], h3: Mapping[str, Any]
) -> dict[str, Any]:
    """Assess H1 first; report H3 but only confirmatory if H1 passes."""

    h1_pass = bool(h1.get("passed", False))
    h3_pass_raw = bool(h3.get("passed", False))
    return {
        "primary_family": ["H1", "H3"],
        "h1": dict(h1),
        "h3": dict(h3),
        "h1_passed": h1_pass,
        "h3_passed_raw": h3_pass_raw,
        "h3_confirmatory_allowed": h1_pass,
        "h3_confirmatory_passed": bool(h1_pass and h3_pass_raw),
        "decision": (
            "H1_PASS_H3_PASS"
            if h1_pass and h3_pass_raw
            else "H1_FAIL_STOP_PRIMARY_CHAIN"
            if not h1_pass
            else "H1_PASS_H3_FAIL"
        ),
    }


__all__ = ["paired_cohort_comparison", "sequential_gate_h1_h3"]
