"""Baselines and calibration utilities (M04/M06)."""

from .baselines import (
    BASELINE_FEATURE_DIM,
    DEFAULT_MODEL_NAMES,
    FEATURE_VARIANTS,
    PREDICTION_SCHEMA,
    load_baseline_samples,
    train_baselines,
    variant_feature_matrix,
)
from .calibrate import (
    DEFAULT_QUANTILES,
    apply_quantile_corrections,
    fit_quantile_corrections,
    fit_temperature_scaling,
    negative_log_likelihood,
    softmax,
    temperature_scale,
)

__all__ = [
    "BASELINE_FEATURE_DIM",
    "DEFAULT_MODEL_NAMES",
    "DEFAULT_QUANTILES",
    "FEATURE_VARIANTS",
    "PREDICTION_SCHEMA",
    "apply_quantile_corrections",
    "fit_quantile_corrections",
    "fit_temperature_scaling",
    "load_baseline_samples",
    "negative_log_likelihood",
    "softmax",
    "temperature_scale",
    "train_baselines",
    "variant_feature_matrix",
]
