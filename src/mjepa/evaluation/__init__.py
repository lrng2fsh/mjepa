"""Metrics, bootstrap, forecast contract and walk-forward evaluation (M04)."""

from .bootstrap import (
    holm_correction,
    moving_block_bootstrap_mean,
    moving_block_indices,
    paired_block_bootstrap,
)
from .forecast_contract import validate_forecast_record
from .metrics import (
    aggregate_daily_asset_equal,
    binary_brier_score,
    binary_log_loss,
    directional_accuracy,
    expected_calibration_error,
    interval_coverage,
    interval_width,
    pinball_loss,
    quantile_loss,
    quantile_loss_vector,
)
from .walkforward import evaluate_baselines

__all__ = [
    "aggregate_daily_asset_equal",
    "binary_brier_score",
    "binary_log_loss",
    "directional_accuracy",
    "evaluate_baselines",
    "expected_calibration_error",
    "holm_correction",
    "interval_coverage",
    "interval_width",
    "moving_block_bootstrap_mean",
    "moving_block_indices",
    "paired_block_bootstrap",
    "pinball_loss",
    "quantile_loss",
    "quantile_loss_vector",
    "validate_forecast_record",
]
