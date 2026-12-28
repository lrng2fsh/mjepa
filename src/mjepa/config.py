"""Strict configuration parsing, validation, hashing and safety guards."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from datetime import date
from pathlib import Path, PureWindowsPath
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .exceptions import BudgetError, ConfigError, RightsError
from .provenance import canonical_json_sha256
from .types import LoadedConfig

SPEC_VERSION = "1.0.0"

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_BLOCKED = 3
EXIT_RUNTIME = 4

TOP_LEVEL_KEYS = {
    "spec_version",
    "mode",
    "data",
    "surface",
    "tokenization",
    "model",
    "train",
    "evaluation",
    "economic",
    "limits",
    "optional",
}

DATA_KEYS = {
    "provider",
    "data_root",
    "artifact_root",
    "calendar",
    "timezone",
    "universe_proposed",
    "pilot_universe_proposed",
    "interval_minutes",
    "lookback_steps",
    "feature_warmup_steps",
    "horizon_steps",
    "primary_horizon_steps",
    "max_quote_age_seconds",
    "standard_multiplier",
    "exclude_session_expiration",
    "min_surface_coverage",
    "pilot_sessions",
    "validation_embargo_sessions",
}

SURFACE_KEYS = {
    "rights",
    "moneyness_edges",
    "tte_days_edges",
    "channels",
    "context_channels",
    "patch_m",
    "patch_e",
    "normalize_clip",
    "normalize_scale_floor",
}

TOKENIZATION_KEYS = {
    "primary",
    "codebook_k",
    "codebook_max_patches",
    "codebook_pad",
    "codebook_unk",
    "mask_distance_weight",
    "ood_percentile",
}

MODEL_KEYS = {
    "d_model",
    "asset_dim",
    "heads",
    "temporal_layers",
    "ffn_dim",
    "dropout",
    "max_parameters",
    "use_asset_id",
    "ema_start",
    "ema_end",
    "loss_beta",
    "variance_weight",
    "covariance_weight",
    "collapse_std_floor",
    "collapse_rank_floor",
    "collapse_cosine_ceiling",
}

TRAIN_KEYS = {
    "device",
    "batch_size",
    "accum_steps",
    "learning_rate",
    "learning_rate_end",
    "weight_decay",
    "warmup_fraction",
    "gradient_clip",
    "max_steps",
    "max_epochs",
    "eval_steps",
    "patience",
    "seeds",
    "final_seed",
    "core_trial_cap",
    "amp",
}

EVALUATION_KEYS = {
    "primary_target",
    "quantiles",
    "rv_floor",
    "bootstrap_days",
    "bootstrap_resamples",
    "bootstrap_seed",
    "min_eval_sessions",
    "primary_min_rel_improvement",
    "min_positive_dev_folds",
    "sealed_holdout",
    "holdout_unlocked",
    "folds",
}

FOLD_KEYS = {"id", "train", "validation", "calibration", "evaluation"}

ECONOMIC_KEYS = {
    "capital_usd",
    "max_position_fraction",
    "max_open_fraction",
    "max_positions",
    "max_per_asset",
    "min_tte_days",
    "max_tte_days",
    "max_spread_relative",
    "entry_delay_steps",
    "exit_horizon_steps",
    "slippage_per_share",
    "commission_per_contract_side",
    "other_fee_per_contract_side",
    "signal_train_quantile",
    "min_trades",
    "max_drawdown_fraction",
}

LIMITS_KEYS = {
    "approved_spend_usd",
    "max_disk_gb_decimal",
    "max_pilot_requests",
    "provider_concurrency",
    "allow_real_data",
    "allow_cloud",
    "allow_external_decisions",
}

OPTIONAL_KEYS = {"peer_features", "probabilistic_paths", "jev", "live_shadow"}

EXPECTED_SURFACE_CHANNELS = [
    "mid_rel",
    "spread_rel",
    "iv",
    "delta",
    "gamma_scaled",
    "theta_daily_rel",
    "vega_rel",
    "rho_rel",
    "log_oi",
    "log_opt_volume",
    "log_bid_size",
    "log_ask_size",
    "log_quote_age",
    "log_cell_count",
    "iv_change",
    "log_mid_change",
]

EXPECTED_CONTEXT_CHANNELS = [
    "r1",
    "r3",
    "r6",
    "rv12",
    "log_volume",
    "mean_log_volume12",
    "range_rel",
    "body_rel",
    "session_fraction",
    "session_sin",
    "session_cos",
    "known_earnings_days",
]

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _reject_nonfinite_constant(value: str) -> None:
    raise ConfigError(f"non-finite JSON constant is not allowed: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ConfigError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def parse_json_strict(text: str) -> Any:
    """Parse strict JSON rejecting duplicates, NaN and Infinity."""

    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except ConfigError:
        raise
    except json.JSONDecodeError as exc:
        message = f"invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}"
        raise ConfigError(message) from exc


def _load_json_file(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read JSON file {path}: {exc}") from exc
    return parse_json_strict(text)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _expect_object(value: Any, path: str, expected_keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{path} must be a JSON object")
    keys = set(value)
    missing = expected_keys - keys
    extra = keys - expected_keys
    if missing:
        raise ConfigError(f"missing field(s) at {path}: {', '.join(sorted(missing))}")
    if extra:
        raise ConfigError(f"unknown field(s) at {path}: {', '.join(sorted(extra))}")
    return value


def _expect_str(value: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{path} must be a string")
    if nonempty and not value.strip():
        raise ConfigError(f"{path} must be a non-empty string")
    return value


def _expect_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path} must be a boolean")
    return value


def _expect_int(value: Any, path: str, *, minimum: int | None = None) -> int:
    if not _is_int(value):
        raise ConfigError(f"{path} must be an integer")
    assert isinstance(value, int)
    if minimum is not None and value < minimum:
        raise ConfigError(f"{path} must be >= {minimum}")
    return value


def _expect_number(
    value: Any,
    path: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: float | None = None,
    exclusive_maximum: float | None = None,
) -> float:
    if not _is_number(value):
        raise ConfigError(f"{path} must be a finite number")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ConfigError(f"{path} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ConfigError(f"{path} must be <= {maximum}")
    if exclusive_minimum is not None and number <= exclusive_minimum:
        raise ConfigError(f"{path} must be > {exclusive_minimum}")
    if exclusive_maximum is not None and number >= exclusive_maximum:
        raise ConfigError(f"{path} must be < {exclusive_maximum}")
    return number


def _expect_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ConfigError(f"{path} must be a list")
    return value


def _expect_unique_str_list(value: Any, path: str) -> list[str]:
    items = _expect_list(value, path)
    out: list[str] = []
    for index, item in enumerate(items):
        text = _expect_str(item, f"{path}[{index}]")
        if text in out:
            raise ConfigError(f"{path} must not contain duplicates")
        out.append(text)
    return out


def _expect_strictly_increasing_numbers(value: Any, path: str) -> list[float]:
    items = _expect_list(value, path)
    if len(items) < 2:
        raise ConfigError(f"{path} must contain at least two edges")
    out = [_expect_number(item, f"{path}[{index}]") for index, item in enumerate(items)]
    if not all(right > left for left, right in zip(out, out[1:], strict=False)):
        raise ConfigError(f"{path} must be strictly increasing")
    return out


def _expect_date(value: Any, path: str) -> date:
    text = _expect_str(value, path)
    if not _DATE_RE.match(text):
        raise ConfigError(f"{path} must use YYYY-MM-DD")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ConfigError(f"{path} is not a valid date: {text}") from exc


def _expect_range(value: Any, path: str) -> tuple[date, date]:
    items = _expect_list(value, path)
    if len(items) != 2:
        raise ConfigError(f"{path} must be a two-element [start, end] date range")
    start = _expect_date(items[0], f"{path}[0]")
    end = _expect_date(items[1], f"{path}[1]")
    if not start < end:
        raise ConfigError(f"{path} start must be before end")
    return start, end


def _validate_data(data_value: Any) -> None:
    data = _expect_object(data_value, "data", DATA_KEYS)
    provider = _expect_str(data["provider"], "data.provider")
    if provider != "synthetic":
        raise ConfigError("data.provider must be 'synthetic' under M00 safety limits")
    _expect_str(data["data_root"], "data.data_root")
    _expect_str(data["artifact_root"], "data.artifact_root")
    _expect_str(data["calendar"], "data.calendar")
    timezone_name = _expect_str(data["timezone"], "data.timezone")
    try:
        ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(f"data.timezone is unknown: {timezone_name}") from exc

    universe = _expect_unique_str_list(data["universe_proposed"], "data.universe_proposed")
    if not universe:
        raise ConfigError("data.universe_proposed must not be empty")
    pilot = _expect_unique_str_list(
        data["pilot_universe_proposed"], "data.pilot_universe_proposed"
    )
    if not pilot:
        raise ConfigError("data.pilot_universe_proposed must not be empty")
    if not set(pilot).issubset(set(universe)):
        raise ConfigError("data.pilot_universe_proposed must be a subset of universe_proposed")

    interval = _expect_int(data["interval_minutes"], "data.interval_minutes", minimum=1)
    if interval != 5:
        raise ConfigError("data.interval_minutes must be 5 for the v1 contract")
    lookback = _expect_int(data["lookback_steps"], "data.lookback_steps", minimum=1)
    warmup = _expect_int(
        data["feature_warmup_steps"], "data.feature_warmup_steps", minimum=0
    )
    if warmup >= lookback:
        raise ConfigError("data.feature_warmup_steps must be smaller than lookback_steps")
    horizons_raw = _expect_list(data["horizon_steps"], "data.horizon_steps")
    if not horizons_raw:
        raise ConfigError("data.horizon_steps must not be empty")
    horizons = [
        _expect_int(item, f"data.horizon_steps[{index}]", minimum=1)
        for index, item in enumerate(horizons_raw)
    ]
    if any(right <= left for left, right in zip(horizons, horizons[1:], strict=False)):
        raise ConfigError("data.horizon_steps must be strictly increasing")
    if horizons != [1, 3, 6, 12]:
        raise ConfigError("data.horizon_steps must be [1, 3, 6, 12] for the v1 contract")
    primary = _expect_int(data["primary_horizon_steps"], "data.primary_horizon_steps", minimum=1)
    if primary not in horizons:
        raise ConfigError("data.primary_horizon_steps must be in data.horizon_steps")
    _expect_int(data["max_quote_age_seconds"], "data.max_quote_age_seconds", minimum=1)
    _expect_int(data["standard_multiplier"], "data.standard_multiplier", minimum=1)
    if not _expect_bool(
        data["exclude_session_expiration"], "data.exclude_session_expiration"
    ):
        raise ConfigError("data.exclude_session_expiration must be true for the v1 default")
    _expect_number(
        data["min_surface_coverage"],
        "data.min_surface_coverage",
        minimum=0.0,
        maximum=1.0,
    )
    _expect_int(data["pilot_sessions"], "data.pilot_sessions", minimum=1)
    _expect_int(
        data["validation_embargo_sessions"],
        "data.validation_embargo_sessions",
        minimum=0,
    )


def _validate_surface(surface_value: Any) -> None:
    surface = _expect_object(surface_value, "surface", SURFACE_KEYS)
    rights = _expect_unique_str_list(surface["rights"], "surface.rights")
    if rights != ["C", "P"]:
        raise ConfigError("surface.rights must be ['C', 'P']")

    moneyness = _expect_strictly_increasing_numbers(
        surface["moneyness_edges"], "surface.moneyness_edges"
    )
    tte = _expect_strictly_increasing_numbers(surface["tte_days_edges"], "surface.tte_days_edges")
    if len(moneyness) - 1 != 16:
        raise ConfigError("surface.moneyness_edges must define exactly 16 bins")
    if len(tte) - 1 != 8:
        raise ConfigError("surface.tte_days_edges must define exactly 8 bins")
    if moneyness[0] >= 0.0 or moneyness[-1] <= 0.0:
        raise ConfigError("surface.moneyness_edges must bracket 0.0")
    if tte[0] < 0.0:
        raise ConfigError("surface.tte_days_edges must be non-negative")

    channels = _expect_unique_str_list(surface["channels"], "surface.channels")
    if channels != EXPECTED_SURFACE_CHANNELS:
        raise ConfigError("surface.channels must match the normative 16-channel v1 order")
    context = _expect_unique_str_list(surface["context_channels"], "surface.context_channels")
    if context != EXPECTED_CONTEXT_CHANNELS:
        raise ConfigError("surface.context_channels must match the normative 12-channel v1 order")

    patch_m = _expect_int(surface["patch_m"], "surface.patch_m", minimum=1)
    patch_e = _expect_int(surface["patch_e"], "surface.patch_e", minimum=1)
    m_bins = len(moneyness) - 1
    e_bins = len(tte) - 1
    if m_bins % patch_m != 0 or e_bins % patch_e != 0:
        raise ConfigError("surface patch dimensions must divide the surface grid")
    patch_count = len(rights) * (m_bins // patch_m) * (e_bins // patch_e)
    if patch_count != 32:
        raise ConfigError("surface patch count must equal 32")
    patch_width = patch_m * patch_e * len(channels) * 2
    if patch_width != 256:
        raise ConfigError("surface patch width must equal 256")
    _expect_number(surface["normalize_clip"], "surface.normalize_clip", exclusive_minimum=0.0)
    _expect_number(
        surface["normalize_scale_floor"],
        "surface.normalize_scale_floor",
        exclusive_minimum=0.0,
    )


def _validate_tokenization(token_value: Any) -> None:
    token = _expect_object(token_value, "tokenization", TOKENIZATION_KEYS)
    primary = _expect_str(token["primary"], "tokenization.primary")
    if primary not in {"continuous", "bins", "codebook"}:
        raise ConfigError("tokenization.primary must be continuous, bins or codebook")
    codebook_k = _expect_int(token["codebook_k"], "tokenization.codebook_k", minimum=2)
    _expect_int(
        token["codebook_max_patches"], "tokenization.codebook_max_patches", minimum=1
    )
    pad = _expect_int(token["codebook_pad"], "tokenization.codebook_pad", minimum=0)
    unk = _expect_int(token["codebook_unk"], "tokenization.codebook_unk", minimum=0)
    if pad == unk:
        raise ConfigError("tokenization.codebook_pad and codebook_unk must differ")
    if max(pad, unk) >= codebook_k:
        raise ConfigError("codebook pad/unk IDs must be below codebook_k")
    _expect_number(
        token["mask_distance_weight"],
        "tokenization.mask_distance_weight",
        minimum=0.0,
    )
    _expect_number(
        token["ood_percentile"],
        "tokenization.ood_percentile",
        exclusive_minimum=0.0,
        exclusive_maximum=1.0,
    )


def _validate_model(model_value: Any) -> None:
    model = _expect_object(model_value, "model", MODEL_KEYS)
    d_model = _expect_int(model["d_model"], "model.d_model", minimum=1)
    asset_dim = _expect_int(model["asset_dim"], "model.asset_dim", minimum=0)
    heads = _expect_int(model["heads"], "model.heads", minimum=1)
    if d_model % heads != 0:
        raise ConfigError("model.d_model must be divisible by model.heads")
    if d_model * 2 + asset_dim + 1 != 273:
        raise ConfigError("model fusion width (2*d_model + asset_dim + 1) must equal 273")
    _expect_int(model["temporal_layers"], "model.temporal_layers", minimum=1)
    _expect_int(model["ffn_dim"], "model.ffn_dim", minimum=1)
    _expect_number(model["dropout"], "model.dropout", minimum=0.0, maximum=1.0)
    _expect_int(model["max_parameters"], "model.max_parameters", minimum=1)
    _expect_bool(model["use_asset_id"], "model.use_asset_id")
    ema_start = _expect_number(
        model["ema_start"], "model.ema_start", exclusive_minimum=0.0, exclusive_maximum=1.0
    )
    ema_end = _expect_number(
        model["ema_end"], "model.ema_end", exclusive_minimum=0.0, exclusive_maximum=1.0
    )
    if ema_start >= ema_end:
        raise ConfigError("model.ema_start must be smaller than model.ema_end")
    for key in ("loss_beta", "variance_weight", "covariance_weight"):
        _expect_number(model[key], f"model.{key}", minimum=0.0)
    _expect_number(
        model["collapse_std_floor"], "model.collapse_std_floor", minimum=0.0, maximum=1.0
    )
    _expect_int(model["collapse_rank_floor"], "model.collapse_rank_floor", minimum=1)
    _expect_number(
        model["collapse_cosine_ceiling"],
        "model.collapse_cosine_ceiling",
        minimum=-1.0,
        maximum=1.0,
    )


def _validate_train(train_value: Any) -> None:
    train = _expect_object(train_value, "train", TRAIN_KEYS)
    device = _expect_str(train["device"], "train.device")
    if device not in {"cpu", "cuda", "mps"}:
        raise ConfigError("train.device must be one of cpu, cuda, mps")
    _expect_int(train["batch_size"], "train.batch_size", minimum=1)
    _expect_int(train["accum_steps"], "train.accum_steps", minimum=1)
    lr = _expect_number(train["learning_rate"], "train.learning_rate", exclusive_minimum=0.0)
    lr_end = _expect_number(
        train["learning_rate_end"], "train.learning_rate_end", minimum=0.0
    )
    if lr_end > lr:
        raise ConfigError("train.learning_rate_end must not exceed learning_rate")
    _expect_number(train["weight_decay"], "train.weight_decay", minimum=0.0)
    _expect_number(
        train["warmup_fraction"], "train.warmup_fraction", minimum=0.0, exclusive_maximum=1.0
    )
    _expect_number(train["gradient_clip"], "train.gradient_clip", exclusive_minimum=0.0)
    _expect_int(train["max_steps"], "train.max_steps", minimum=1)
    _expect_int(train["max_epochs"], "train.max_epochs", minimum=1)
    _expect_int(train["eval_steps"], "train.eval_steps", minimum=1)
    _expect_int(train["patience"], "train.patience", minimum=0)

    seeds_raw = _expect_list(train["seeds"], "train.seeds")
    if not seeds_raw:
        raise ConfigError("train.seeds must not be empty")
    seeds = [
        _expect_int(seed, f"train.seeds[{index}]", minimum=0)
        for index, seed in enumerate(seeds_raw)
    ]
    if len(set(seeds)) != len(seeds):
        raise ConfigError("train.seeds must not contain duplicates")
    final_seed = _expect_int(train["final_seed"], "train.final_seed", minimum=0)
    if final_seed not in seeds:
        raise ConfigError("train.final_seed must be one of train.seeds")
    _expect_int(train["core_trial_cap"], "train.core_trial_cap", minimum=1)
    _expect_bool(train["amp"], "train.amp")


def _validate_evaluation(evaluation_value: Any) -> None:
    evaluation = _expect_object(evaluation_value, "evaluation", EVALUATION_KEYS)
    _expect_str(evaluation["primary_target"], "evaluation.primary_target")
    quantiles_raw = _expect_list(evaluation["quantiles"], "evaluation.quantiles")
    if not quantiles_raw:
        raise ConfigError("evaluation.quantiles must not be empty")
    quantiles = [
        _expect_number(
            item,
            f"evaluation.quantiles[{index}]",
            exclusive_minimum=0.0,
            exclusive_maximum=1.0,
        )
        for index, item in enumerate(quantiles_raw)
    ]
    if not all(right > left for left, right in zip(quantiles, quantiles[1:], strict=False)):
        raise ConfigError("evaluation.quantiles must be strictly increasing")
    _expect_number(evaluation["rv_floor"], "evaluation.rv_floor", exclusive_minimum=0.0)
    _expect_int(evaluation["bootstrap_days"], "evaluation.bootstrap_days", minimum=1)
    _expect_int(
        evaluation["bootstrap_resamples"], "evaluation.bootstrap_resamples", minimum=1
    )
    _expect_int(evaluation["bootstrap_seed"], "evaluation.bootstrap_seed", minimum=0)
    _expect_int(evaluation["min_eval_sessions"], "evaluation.min_eval_sessions", minimum=1)
    _expect_number(
        evaluation["primary_min_rel_improvement"],
        "evaluation.primary_min_rel_improvement",
        minimum=0.0,
    )
    _expect_int(
        evaluation["min_positive_dev_folds"],
        "evaluation.min_positive_dev_folds",
        minimum=0,
    )
    sealed_holdout = _expect_str(evaluation["sealed_holdout"], "evaluation.sealed_holdout")
    if _expect_bool(evaluation["holdout_unlocked"], "evaluation.holdout_unlocked"):
        raise ConfigError("evaluation.holdout_unlocked must remain false during M00")

    folds_raw = _expect_list(evaluation["folds"], "evaluation.folds")
    if not folds_raw:
        raise ConfigError("evaluation.folds must not be empty")
    fold_ids: set[str] = set()
    for index, fold_value in enumerate(folds_raw):
        fold_path = f"evaluation.folds[{index}]"
        fold = _expect_object(fold_value, fold_path, FOLD_KEYS)
        fold_id = _expect_str(fold["id"], f"{fold_path}.id")
        if fold_id in fold_ids:
            raise ConfigError(f"duplicate fold id: {fold_id}")
        fold_ids.add(fold_id)
        ranges = [
            _expect_range(fold[key], f"{fold_path}.{key}")
            for key in ("train", "validation", "calibration", "evaluation")
        ]
        for left, right in zip(ranges, ranges[1:], strict=False):
            if right[0] < left[1]:
                raise ConfigError(
                    f"{fold_path} ranges must be chronological and non-overlapping"
                )
    if sealed_holdout not in fold_ids:
        raise ConfigError("evaluation.sealed_holdout must reference a configured fold")


def _validate_economic(economic_value: Any) -> None:
    economic = _expect_object(economic_value, "economic", ECONOMIC_KEYS)
    _expect_number(economic["capital_usd"], "economic.capital_usd", exclusive_minimum=0.0)
    _expect_number(
        economic["max_position_fraction"],
        "economic.max_position_fraction",
        minimum=0.0,
        maximum=1.0,
    )
    _expect_number(
        economic["max_open_fraction"],
        "economic.max_open_fraction",
        minimum=0.0,
        maximum=1.0,
    )
    _expect_int(economic["max_positions"], "economic.max_positions", minimum=1)
    _expect_int(economic["max_per_asset"], "economic.max_per_asset", minimum=1)
    min_tte = _expect_number(economic["min_tte_days"], "economic.min_tte_days", minimum=0.0)
    max_tte = _expect_number(economic["max_tte_days"], "economic.max_tte_days", minimum=0.0)
    if max_tte <= min_tte:
        raise ConfigError("economic.max_tte_days must be greater than economic.min_tte_days")
    _expect_number(
        economic["max_spread_relative"], "economic.max_spread_relative", exclusive_minimum=0.0
    )
    _expect_int(economic["entry_delay_steps"], "economic.entry_delay_steps", minimum=0)
    _expect_int(economic["exit_horizon_steps"], "economic.exit_horizon_steps", minimum=1)
    _expect_number(
        economic["slippage_per_share"], "economic.slippage_per_share", minimum=0.0
    )
    _expect_number(
        economic["commission_per_contract_side"],
        "economic.commission_per_contract_side",
        minimum=0.0,
    )
    _expect_number(
        economic["other_fee_per_contract_side"],
        "economic.other_fee_per_contract_side",
        minimum=0.0,
    )
    _expect_number(
        economic["signal_train_quantile"],
        "economic.signal_train_quantile",
        exclusive_minimum=0.0,
        exclusive_maximum=1.0,
    )
    _expect_int(economic["min_trades"], "economic.min_trades", minimum=0)
    _expect_number(
        economic["max_drawdown_fraction"],
        "economic.max_drawdown_fraction",
        exclusive_minimum=0.0,
        maximum=1.0,
    )


def _validate_limits(limits_value: Any) -> None:
    limits = _expect_object(limits_value, "limits", LIMITS_KEYS)
    _expect_number(limits["approved_spend_usd"], "limits.approved_spend_usd", minimum=0.0)
    _expect_number(
        limits["max_disk_gb_decimal"], "limits.max_disk_gb_decimal", exclusive_minimum=0.0
    )
    _expect_int(limits["max_pilot_requests"], "limits.max_pilot_requests", minimum=0)
    _expect_int(limits["provider_concurrency"], "limits.provider_concurrency", minimum=1)
    for key in ("allow_real_data", "allow_cloud", "allow_external_decisions"):
        if _expect_bool(limits[key], f"limits.{key}"):
            raise ConfigError(f"limits.{key} must remain false under M00 safety limits")


def _validate_optional(optional_value: Any) -> None:
    optional = _expect_object(optional_value, "optional", OPTIONAL_KEYS)
    for key in sorted(OPTIONAL_KEYS):
        if _expect_bool(optional[key], f"optional.{key}"):
            raise ConfigError(f"optional.{key} must remain false under M00 safety limits")


def validate_config(obj: Any) -> dict[str, Any]:
    """Validate a parsed configuration object and return a deep copy."""

    config = _expect_object(obj, "config", TOP_LEVEL_KEYS)
    spec_version = _expect_str(config["spec_version"], "spec_version")
    if spec_version != SPEC_VERSION:
        raise ConfigError(f"spec_version must be {SPEC_VERSION}")
    mode = _expect_str(config["mode"], "mode")
    if mode != "synthetic":
        raise ConfigError("mode must be 'synthetic' under M00 safety limits")

    _validate_data(config["data"])
    _validate_surface(config["surface"])
    _validate_tokenization(config["tokenization"])
    _validate_model(config["model"])
    _validate_train(config["train"])
    _validate_evaluation(config["evaluation"])
    _validate_economic(config["economic"])
    _validate_limits(config["limits"])
    _validate_optional(config["optional"])
    return copy.deepcopy(config)


def resolve_config_path(config: Mapping[str, Any], key: str, root: Path) -> Path:
    """Resolve a configured data/artifact root safely inside a repository root."""

    data = config.get("data")
    if not isinstance(data, Mapping):
        raise ConfigError("config.data must be an object")
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"data.{key} must be a non-empty string")
    if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
        raise ConfigError(f"data.{key} must be relative to the repository root")
    if PureWindowsPath(value).drive:
        raise ConfigError(f"data.{key} must not contain a drive prefix")
    candidate = Path(value)
    if not candidate.parts:
        raise ConfigError(f"data.{key} must resolve to a child of the repository root")
    if any(part == ".." for part in candidate.parts):
        raise ConfigError(
            f"data.{key} must be a relative path that stays within the repository root"
        )
    root_resolved = root.resolve()
    resolved = (root_resolved / candidate).resolve()
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
        raise ConfigError(f"data.{key} must resolve to a child of the repository root")
    return resolved


def load_config(path: str | Path, *, root: str | Path | None = None) -> LoadedConfig:
    """Read, strictly validate, hash and path-check a configuration file."""

    config_path = Path(path)
    parsed = _load_json_file(config_path)
    config = validate_config(parsed)
    if root is None:
        resolved_config = config_path.resolve()
        root_path = (
            resolved_config.parent.parent
            if resolved_config.parent.name == "configs"
            else resolved_config.parent
        )
    else:
        root_path = Path(root).resolve()
    data_dir = resolve_config_path(config, "data_root", root_path)
    artifact_dir = resolve_config_path(config, "artifact_root", root_path)
    if data_dir == artifact_dir:
        raise ConfigError("data.data_root and data.artifact_root must differ")
    if data_dir in artifact_dir.parents or artifact_dir in data_dir.parents:
        raise ConfigError("data.data_root and data.artifact_root must not nest each other")
    return LoadedConfig(
        path=config_path,
        root=root_path,
        raw=config,
        sha256=canonical_json_sha256(config),
        data_dir=data_dir,
        artifact_dir=artifact_dir,
    )


def config_raw(config: LoadedConfig | Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the validated raw mapping from either supported config type."""

    if isinstance(config, LoadedConfig):
        return config.raw
    return config


def ensure_budget(
    config: LoadedConfig | Mapping[str, Any],
    *,
    cost_usd: float = 0.0,
    requests: int = 0,
) -> None:
    """Fail closed when a requested action exceeds configured budget/request caps."""

    if not math.isfinite(cost_usd) or cost_usd < 0.0:
        raise BudgetError("cost_usd must be a finite non-negative number")
    if not _is_int(requests) or requests < 0:
        raise BudgetError("requests must be a non-negative integer")
    limits = config_raw(config).get("limits")
    if not isinstance(limits, Mapping):
        raise BudgetError("validated limits section is missing")
    approved_spend = float(limits["approved_spend_usd"])
    max_requests = int(limits["max_pilot_requests"])
    if cost_usd > approved_spend:
        raise BudgetError(
            f"requested cost {cost_usd:.6f} USD exceeds approved spend {approved_spend:.6f} USD"
        )
    if requests > max_requests:
        raise BudgetError(
            f"requested {requests} calls exceeds max_pilot_requests={max_requests}"
        )


def ensure_permission(
    config: LoadedConfig | Mapping[str, Any],
    operation: str,
    *,
    provider: str | None = None,
) -> None:
    """Fail closed on unauthorized provider, cloud, external-decision or optional use."""

    raw = config_raw(config)
    limits = raw.get("limits")
    optional = raw.get("optional")
    if not isinstance(limits, Mapping) or not isinstance(optional, Mapping):
        raise RightsError("validated limits/optional sections are missing")
    if provider is not None and provider != "synthetic":
        if not bool(limits["allow_real_data"]):
            raise RightsError(
                f"provider {provider!r} requires an approved rights manifest and allow_real_data"
            )
    if operation == "local":
        return
    if operation in {"real_data", "provider"}:
        if not bool(limits["allow_real_data"]):
            raise RightsError("real data operations are disabled by config limits")
        return
    if operation == "cloud":
        if not bool(limits["allow_cloud"]):
            raise RightsError("cloud operations are disabled by config limits")
        return
    if operation == "external_decision":
        if not bool(limits["allow_external_decisions"]):
            raise RightsError("external decision providers are disabled by config limits")
        return
    if operation == "jev":
        if not bool(optional["jev"]):
            raise RightsError("optional Jev integration is disabled")
        return
    raise RightsError(f"unknown operation: {operation}")
