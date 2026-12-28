"""Restricted real-data research evaluation using local ThetaData SDK raw files.

This is an explicitly labelled restricted study on option-derived underlying
price observations (no fabricated OHLCV/volume). It uses config-defined
chronological folds D1/D2/D3, enforces the configured minimum evaluation-day
gate, and never accesses the sealed holdout F. It is not a G0/G1/G2 claim;
``scientific_pass`` stays false pending independent review.
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .config import config_raw
from .data.calendar import session_bounds_open_close, trading_sessions
from .evaluation.bootstrap import holm_correction, paired_block_bootstrap
from .evaluation.metrics import aggregate_daily_asset_equal, interval_coverage, interval_width
from .exceptions import ConfigError, GateError
from .provenance import atomic_write_json, canonical_json_sha256, sha256_file
from .types import LoadedConfig


def _code_revision(root: Path) -> str:
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        raise ConfigError("real evaluation requires a clean Git revision") from None
    revision = completed.stdout.strip()
    if status.returncode != 0 or completed.returncode != 0 or len(revision) != 40:
        raise ConfigError("real evaluation requires a clean Git revision")
    if status.stdout.strip():
        raise ConfigError("real evaluation requires a clean tracked Git worktree")
    return revision


def _environment() -> dict[str, str]:
    return {"python": sys.version.split()[0], "platform": platform.platform()}

PRICE_ONLY_FEATURES = (
    "r1",
    "r3",
    "r6",
    "rv6",
    "rv12",
    "log_rv6",
    "log_rv12",
    "log_ewma",
)
IV_FEATURES = (
    "iv_median",
    "iv_atm",
    "iv_change_6",
    "iv_term_slope",
    "iv_skew",
    "iv_iqr",
)
QUOTE_FEATURES = (
    "spread_rel_median",
    "quote_valid_frac",
    "log_oi_sum",
    "n_contracts",
)
GREEK_FEATURES = ("delta_abs_median", "theta_abs_median", "vega_median")
NO_GREEK_FEATURES = PRICE_ONLY_FEATURES + IV_FEATURES + QUOTE_FEATURES
FEATURE_NAMES: tuple[str, ...] = NO_GREEK_FEATURES + GREEK_FEATURES
HORIZON_STEPS = 6
LOOKBACK_STEPS = 12
RV_FLOOR = 1e-12


def _load_session_frames(
    raw_root: Path, asset: str, session: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    day_dir = raw_root / session
    paths = {
        "greeks": day_dir / f"{asset}_greeks.csv.gz",
        "oi": day_dir / f"{asset}_open_interest.csv.gz",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ConfigError(f"missing raw research files: {missing}")
    greeks = pd.read_csv(paths["greeks"])
    oi = pd.read_csv(paths["oi"])
    for frame in (greeks, oi):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        if frame["timestamp"].isna().any():
            raise ConfigError("raw research file contains invalid timestamp")
    return greeks, oi


def _option_features_by_timestamp(
    greeks: pd.DataFrame,
    oi: pd.DataFrame,
    session: str,
    *,
    exclude_session_expiration: bool = True,
    session_open: datetime | None = None,
) -> dict[pd.Timestamp, dict[str, float]]:
    key = ["symbol", "expiration", "strike", "right", "timestamp"]
    frame = greeks.copy()
    expiry = pd.to_datetime(frame["expiration"], errors="coerce")
    dte = (expiry - pd.Timestamp(session)).dt.days
    min_dte = 1 if exclude_session_expiration else 0
    frame = frame[(dte >= min_dte) & (dte <= 21)].copy()
    frame["dte"] = dte[(dte >= min_dte) & (dte <= 21)]
    merged = frame.drop_duplicates(key)
    open_ts = pd.Timestamp(session_open) if session_open is not None else None
    oi_frame = oi
    if open_ts is not None:
        oi_frame = oi[oi["timestamp"] <= open_ts]
        if oi_frame.empty and not oi.empty:
            raise ConfigError("no OI rows available at or before session open")
    oi_small = oi_frame.drop_duplicates(["symbol", "expiration", "strike", "right"]).copy()
    oi_small["oi_key"] = (
        oi_small["symbol"].astype(str)
        + "|"
        + oi_small["expiration"].astype(str)
        + "|"
        + oi_small["strike"].astype(str)
        + "|"
        + oi_small["right"].astype(str)
    )
    oi_lookup = (
        oi_small.groupby("oi_key")["open_interest"].sum().astype(float).to_dict()
    )
    merged["oi_key"] = (
        merged["symbol"].astype(str)
        + "|"
        + merged["expiration"].astype(str)
        + "|"
        + merged["strike"].astype(str)
        + "|"
        + merged["right"].astype(str)
    )
    # First-order Greek response bid/ask matches the quote endpoint on overlap.
    merged["q_bid"] = pd.to_numeric(merged["bid"], errors="coerce")
    merged["q_ask"] = pd.to_numeric(merged["ask"], errors="coerce")
    merged["mid"] = 0.5 * (merged["q_bid"] + merged["q_ask"])
    merged["spread_rel"] = (merged["q_ask"] - merged["q_bid"]) / merged["mid"]
    merged["valid_quote"] = (
        (merged["q_bid"] > 0)
        & (merged["q_ask"] >= merged["q_bid"])
        & (merged["mid"] > 0)
    )
    merged["abs_delta"] = pd.to_numeric(merged["delta"], errors="coerce").abs()
    merged["iv"] = pd.to_numeric(merged["implied_vol"], errors="coerce")
    merged["theta_num"] = pd.to_numeric(merged["theta"], errors="coerce").abs()
    merged["vega_num"] = pd.to_numeric(merged["vega"], errors="coerce")
    merged["open_interest"] = merged["oi_key"].map(oi_lookup).fillna(0.0)
    by_ts: dict[pd.Timestamp, dict[str, float]] = {}
    for timestamp, group in merged.groupby("timestamp", sort=True):
        ts = pd.Timestamp(timestamp)
        valid = group[group["valid_quote"]]
        if valid.empty:
            valid = group
        iv_series = valid["iv"]
        iv_good = iv_series[np.isfinite(iv_series) & (iv_series > 0) & (iv_series < 5)]
        atm = valid[
            valid["abs_delta"].notna()
            & (valid["abs_delta"] >= 0.25)
            & (valid["abs_delta"] <= 0.75)
        ]
        atm_iv = atm["iv"]
        atm_good = atm_iv[np.isfinite(atm_iv) & (atm_iv > 0) & (atm_iv < 5)]
        spread = valid["spread_rel"]
        spread_good = spread[np.isfinite(spread)]
        delta = valid["abs_delta"]
        delta_good = delta[np.isfinite(delta)]
        theta = valid["theta_num"]
        theta_good = theta[np.isfinite(theta)]
        vega = valid["vega_num"]
        vega_good = vega[np.isfinite(vega)]
        iv_median_value = (
            float(iv_good.median()) if len(iv_good) else float("nan")
        )
        iv_atm_value = (
            float(atm_good.median())
            if len(atm_good)
            else iv_median_value
        )
        iv_iqr_value = (
            float(
                np.quantile(iv_good.to_numpy(dtype=np.float64), 0.75)
                - np.quantile(iv_good.to_numpy(dtype=np.float64), 0.25)
            )
            if len(iv_good) >= 2
            else float("nan")
        )
        atm_valid = atm[atm["iv"].notna()]
        iv_term_slope = float("nan")
        if not atm_valid.empty and "dte" in atm_valid.columns:
            by_dte = (
                atm_valid[np.isfinite(atm_valid["iv"]) & (atm_valid["iv"] > 0)]
                .groupby("dte")["iv"]
                .median()
                .sort_index()
            )
            if len(by_dte) >= 2:
                iv_term_slope = float(
                    float(by_dte.iloc[1]) - float(by_dte.iloc[0])
                )
        iv_skew = float("nan")
        if not atm_valid.empty and "right" in atm_valid.columns:
            atm_good_right = atm_valid[
                np.isfinite(atm_valid["iv"]) & (atm_valid["iv"] > 0)
            ]
            puts = atm_good_right[atm_good_right["right"] == "PUT"]["iv"]
            calls = atm_good_right[atm_good_right["right"] == "CALL"]["iv"]
            if len(puts) and len(calls):
                iv_skew = float(float(puts.median()) - float(calls.median()))
        by_ts[ts] = {
            "iv_median": iv_median_value,
            "iv_atm": iv_atm_value,
            "iv_change_6": float("nan"),
            "iv_term_slope": iv_term_slope,
            "iv_skew": iv_skew,
            "iv_iqr": iv_iqr_value,
            "spread_rel_median": float(spread_good.median())
            if len(spread_good)
            else float("nan"),
            "quote_valid_frac": float(group["valid_quote"].mean()),
            "delta_abs_median": float(delta_good.median())
            if len(delta_good)
            else float("nan"),
            "theta_abs_median": float(theta_good.median())
            if len(theta_good)
            else float("nan"),
            "vega_median": float(vega_good.median())
            if len(vega_good)
            else float("nan"),
            "log_oi_sum": float(np.log1p(max(0.0, valid["open_interest"].sum()))),
            "n_contracts": float(len(valid)),
        }
    return by_ts


def _underlying_series(greeks: pd.DataFrame) -> pd.Series:
    grouped = greeks.groupby("timestamp", sort=True)["underlying_price"].median()
    series = pd.to_numeric(grouped, errors="coerce").dropna()
    series = series[series > 0]
    if len(series) < LOOKBACK_STEPS + HORIZON_STEPS + 1:
        raise ConfigError("insufficient underlying price observations")
    return series


def build_real_pilot_rows(
    raw_root: Path,
    asset: str,
    session: str,
    *,
    exclude_session_expiration: bool = True,
) -> list[dict[str, Any]]:
    greeks, oi = _load_session_frames(raw_root, asset, session)
    session_open, session_close = session_bounds_open_close(session)
    open_ts = pd.Timestamp(session_open)
    close_ts = pd.Timestamp(session_close)
    greeks = greeks[(greeks["timestamp"] >= open_ts) & (greeks["timestamp"] <= close_ts)]
    if greeks.empty:
        raise ConfigError(f"no in-session Greek rows for {asset} {session}")
    underlying = _underlying_series(greeks)
    timestamps = list(underlying.index)
    prices = underlying.to_numpy(dtype=np.float64)
    log_returns = np.diff(np.log(prices))
    ewma_by_step = np.zeros(len(log_returns) + 1, dtype=np.float64)
    ewma = 0.0
    for step, value in enumerate(log_returns):
        ewma = float(value * value) if step == 0 else 0.94 * ewma + 0.06 * float(
            value * value
        )
        ewma_by_step[step + 1] = ewma
    option_features = _option_features_by_timestamp(
        greeks,
        oi,
        session,
        exclude_session_expiration=exclude_session_expiration,
        session_open=session_open,
    )
    rows: list[dict[str, Any]] = []
    for index in range(LOOKBACK_STEPS, len(timestamps) - HORIZON_STEPS):
        ts = pd.Timestamp(timestamps[index])
        window = log_returns[index - LOOKBACK_STEPS : index]
        if window.shape[0] != LOOKBACK_STEPS:
            continue
        future = log_returns[index : index + HORIZON_STEPS]
        if future.shape[0] != HORIZON_STEPS:
            continue
        r_h = float(np.sum(future))
        rv_h = float(np.sum(future * future))
        y_h = math.log(max(rv_h, RV_FLOOR))
        recent6 = log_returns[index - 6 : index]
        past_rv6_mean = (
            float(np.mean(recent6 * recent6)) if recent6.shape[0] == 6 else float("nan")
        )
        rv6 = float(np.sum(recent6 * recent6))
        rv12 = float(np.sum(window * window))
        ewma_variance = float(ewma_by_step[index])
        features: dict[str, float] = {
            "r1": float(log_returns[index - 1]),
            "r3": float(np.sum(log_returns[index - 3 : index])),
            "r6": float(np.sum(log_returns[index - 6 : index])),
            "rv6": rv6,
            "rv12": rv12,
            "log_rv6": math.log(max(rv6, RV_FLOOR)),
            "log_rv12": math.log(max(rv12, RV_FLOOR)),
            "log_ewma": math.log(
                max(HORIZON_STEPS * ewma_variance, RV_FLOOR)
            ),
        }
        opt = option_features.get(ts, {})
        for name in FEATURE_NAMES[len(PRICE_ONLY_FEATURES) :]:
            features[name] = float(opt.get(name, float("nan")))
        prev_ts = pd.Timestamp(timestamps[index - 6])
        prev_opt = option_features.get(prev_ts, {})
        iv_now = features["iv_atm"]
        iv_prev = float(prev_opt.get("iv_atm", float("nan")))
        features["iv_change_6"] = (
            iv_now - iv_prev if np.isfinite(iv_now) and np.isfinite(iv_prev) else float("nan")
        )
        rows.append(
            {
                "asset_id": asset,
                "session_date": session,
                "decision_ts": ts.to_pydatetime(),
                "underlying_price": float(prices[index]),
                "R_H": r_h,
                "RV_H": rv_h,
                "Y_H": y_h,
                "past_rv6_mean": past_rv6_mean,
                "ewma_variance": ewma_variance,
                "features": features,
            }
        )
    return rows


def _prepare_matrix(
    rows: list[dict[str, Any]], names: tuple[str, ...], medians: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(
        [[float(row["features"].get(name, float("nan"))) for name in names] for row in rows],
        dtype=np.float64,
    )
    if medians is None:
        medians = np.nanmedian(matrix, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(matrix), matrix, medians[None, :])
    return filled, medians


def _empirical_quantiles(values: np.ndarray) -> np.ndarray:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return np.zeros(3, dtype=np.float64)
    return np.asarray(
        [np.quantile(finite, q, method="linear") for q in (0.1, 0.5, 0.9)],
        dtype=np.float64,
    )


def _fit_residual_ridge(
    train_rows: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]],
    evaluation_rows: list[dict[str, Any]],
    feature_names: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Per-asset ridge point fit with per-asset calibration residual quantiles."""

    evaluation_assets = sorted({str(row["asset_id"]) for row in evaluation_rows})
    predictions = {
        "q10": np.zeros(len(evaluation_rows), dtype=np.float64),
        "q50": np.zeros(len(evaluation_rows), dtype=np.float64),
        "q90": np.zeros(len(evaluation_rows), dtype=np.float64),
    }
    per_asset_calibration: dict[str, np.ndarray] = {}
    all_calibration_residuals: list[np.ndarray] = []
    models: dict[str, tuple[Ridge, np.ndarray, np.ndarray, np.ndarray]] = {}
    for asset in evaluation_assets:
        asset_train = [row for row in train_rows if str(row["asset_id"]) == asset]
        asset_cal = [row for row in calibration_rows if str(row["asset_id"]) == asset]
        if not asset_train or not asset_cal:
            raise ConfigError(f"missing train/calibration rows for asset {asset}")
        x_train, medians = _prepare_matrix(asset_train, feature_names)
        x_cal, _ = _prepare_matrix(asset_cal, feature_names, medians)
        mean = np.mean(x_train, axis=0)
        scale = np.std(x_train, axis=0)
        scale = np.where(scale > 1e-8, scale, 1.0)
        y_train = np.asarray([row["Y_H"] for row in asset_train], dtype=np.float64)
        model = Ridge(alpha=1.0)
        model.fit((x_train - mean) / scale, y_train)
        cal_pred = model.predict((x_cal - mean) / scale)
        y_cal = np.asarray([row["Y_H"] for row in asset_cal], dtype=np.float64)
        residuals = y_cal - cal_pred
        per_asset_calibration[asset] = residuals
        all_calibration_residuals.append(residuals)
        models[asset] = (model, medians, mean, scale)
    pooled_residuals = (
        np.concatenate(all_calibration_residuals)
        if all_calibration_residuals
        else np.zeros(0, dtype=np.float64)
    )
    pooled_q = _empirical_quantiles(pooled_residuals)
    params: dict[str, Any] = {"per_asset": {}}
    for asset, (model, medians, mean, scale) in models.items():
        asset_eval_indices = [
            index
            for index, row in enumerate(evaluation_rows)
            if str(row["asset_id"]) == asset
        ]
        asset_eval = [evaluation_rows[index] for index in asset_eval_indices]
        x_eval, _ = _prepare_matrix(asset_eval, feature_names, medians)
        pred = model.predict((x_eval - mean) / scale)
        residuals = per_asset_calibration[asset]
        q = (
            _empirical_quantiles(residuals)
            if residuals.size >= 200
            else pooled_q
        )
        params["per_asset"][asset] = {
            "calibration_rows": int(residuals.size),
            "used_pooled_fallback": bool(residuals.size < 200),
        }
        for local_index, global_index in enumerate(asset_eval_indices):
            predictions["q10"][global_index] = pred[local_index] + q[0]
            predictions["q50"][global_index] = pred[local_index] + q[1]
            predictions["q90"][global_index] = pred[local_index] + q[2]
    return predictions, params


def _fit_quantile_gbr(
    train_rows: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]],
    evaluation_rows: list[dict[str, Any]],
    feature_names: tuple[str, ...],
    *,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Per-asset HistGradientBoosting quantile models with conformal calibration."""

    evaluation_assets = sorted({str(row["asset_id"]) for row in evaluation_rows})
    predictions = {
        "q10": np.zeros(len(evaluation_rows), dtype=np.float64),
        "q50": np.zeros(len(evaluation_rows), dtype=np.float64),
        "q90": np.zeros(len(evaluation_rows), dtype=np.float64),
    }
    params: dict[str, Any] = {
        "per_asset": {},
        "params": {
            "max_iter": 80,
            "max_depth": 3,
            "learning_rate": 0.05,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
            "random_state": int(seed),
        },
    }
    for asset in evaluation_assets:
        asset_train = [row for row in train_rows if str(row["asset_id"]) == asset]
        asset_cal = [row for row in calibration_rows if str(row["asset_id"]) == asset]
        asset_eval = [row for row in evaluation_rows if str(row["asset_id"]) == asset]
        if not asset_train or not asset_cal or not asset_eval:
            raise ConfigError(f"missing rows for GBR asset {asset}")
        x_train, medians = _prepare_matrix(asset_train, feature_names)
        x_cal, _ = _prepare_matrix(asset_cal, feature_names, medians)
        x_eval, _ = _prepare_matrix(asset_eval, feature_names, medians)
        y_train = np.asarray([row["Y_H"] for row in asset_train], dtype=np.float64)
        y_cal = np.asarray([row["Y_H"] for row in asset_cal], dtype=np.float64)
        raw_cal: dict[float, np.ndarray] = {}
        raw_eval: dict[float, np.ndarray] = {}
        for tau in (0.1, 0.5, 0.9):
            model = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=tau,
                max_iter=80,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=40,
                l2_regularization=1.0,
                random_state=int(seed),
            )
            model.fit(x_train, y_train)
            raw_cal[tau] = np.asarray(model.predict(x_cal), dtype=np.float64)
            raw_eval[tau] = np.asarray(model.predict(x_eval), dtype=np.float64)
        cal_stack = np.sort(np.vstack([raw_cal[tau] for tau in (0.1, 0.5, 0.9)]), axis=0)
        eval_stack = np.sort(
            np.vstack([raw_eval[tau] for tau in (0.1, 0.5, 0.9)]), axis=0
        )
        conformity = np.maximum(cal_stack[0] - y_cal, y_cal - cal_stack[2])
        level = min(1.0, 0.8 * (1.0 + 1.0 / max(1, conformity.size)))
        adjustment = float(np.quantile(conformity, level, method="higher"))
        median_shift = float(np.median(y_cal - cal_stack[1]))
        eval_q10 = eval_stack[0] - adjustment
        eval_q50 = eval_stack[1] + median_shift
        eval_q90 = eval_stack[2] + adjustment
        ordered = np.sort(np.vstack([eval_q10, eval_q50, eval_q90]), axis=0)
        asset_eval_indices = [
            index
            for index, row in enumerate(evaluation_rows)
            if str(row["asset_id"]) == asset
        ]
        for local_index, global_index in enumerate(asset_eval_indices):
            predictions["q10"][global_index] = float(ordered[0, local_index])
            predictions["q50"][global_index] = float(ordered[1, local_index])
            predictions["q90"][global_index] = float(ordered[2, local_index])
        params["per_asset"][asset] = {
            "conformal_adjustment": adjustment,
            "median_shift": median_shift,
            "calibration_conformity_n": int(conformity.size),
        }
    return predictions, params


def _evaluate_model(
    model_name: str,
    rows: list[dict[str, Any]],
    predictions: dict[str, np.ndarray],
) -> dict[str, Any]:
    joined: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        joined.append(
            {
                "asset_id": row["asset_id"],
                "decision_ts": row["decision_ts"],
                "Y_H": row["Y_H"],
                "q10": float(predictions["q10"][index]),
                "q50": float(predictions["q50"][index]),
                "q90": float(predictions["q90"][index]),
            }
        )
    aggregated = aggregate_daily_asset_equal(joined)
    y_true = [row["Y_H"] for row in joined]
    coverage = interval_coverage(
        y_true,
        [row["q10"] for row in joined],
        [row["q90"] for row in joined],
    )
    width = interval_width(
        [row["q10"] for row in joined],
        [row["q90"] for row in joined],
    )
    daily = {str(item["day"]): float(item["loss"]) for item in aggregated["daily"]}
    if coverage is None:
        calibration_status = "unknown"
    elif 0.75 <= coverage <= 0.85:
        calibration_status = "calibrated"
    else:
        calibration_status = "uncalibrated"
    return {
        "model": model_name,
        "rows": len(joined),
        "day_count": aggregated["day_count"],
        "asset_day_count": aggregated["asset_day_count"],
        "pinball_loss": aggregated["loss"],
        "coverage_q10_q90": coverage if joined else None,
        "interval_width_mean": width if joined else None,
        "calibration_status": calibration_status,
        "calibration_coverage_band": [0.75, 0.85],
        "daily": aggregated["daily"],
        "daily_loss_series": daily,
    }


def _in_range(session: str, bounds: Sequence[Any]) -> bool:
    start = str(bounds[0])
    end = str(bounds[1])
    return start <= session < end


def _fold_specs(config: LoadedConfig, folds: Sequence[str]) -> dict[str, Mapping[str, Any]]:
    raw = config_raw(config)
    evaluation = raw["evaluation"]
    assert isinstance(evaluation, Mapping)
    fold_defs = {
        str(item["id"]): item
        for item in evaluation["folds"]
        if isinstance(item, Mapping)
    }
    sealed = str(evaluation.get("sealed_holdout", "F"))
    result: dict[str, Mapping[str, Any]] = {}
    for fold_id in folds:
        if fold_id == sealed:
            raise GateError("sealed holdout cannot be selected by default evaluation")
        if fold_id not in fold_defs:
            raise ConfigError(f"unknown fold: {fold_id}")
        result[fold_id] = fold_defs[fold_id]
    return result


def _sessions_for_fold(
    fold: Mapping[str, Any], sessions: Sequence[str], *, embargo: int = 1
) -> dict[str, list[str]]:
    roles = ("train", "validation", "calibration", "evaluation")
    out: dict[str, list[str]] = {}
    for role in roles:
        bounds = fold[role]
        in_range = [session for session in sessions if _in_range(session, bounds)]
        # Match canonical split policy: leading embargo session(s) for
        # validation/calibration/evaluation roles (not train).
        out[role] = (
            in_range[embargo:] if role != "train" and embargo > 0 else in_range
        )
    return out


def _select_rows(
    rows: Sequence[dict[str, Any]], sessions: Sequence[str]
) -> list[dict[str, Any]]:
    allowed = set(sessions)
    return [row for row in rows if row["session_date"] in allowed]


def _compare(
    baseline_daily: Mapping[str, float],
    model_daily: Mapping[str, float],
    eval_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    return paired_block_bootstrap(
        baseline_daily,
        model_daily,
        block_length=int(eval_cfg["bootstrap_days"]),
        resamples=int(eval_cfg["bootstrap_resamples"]),
        seed=int(eval_cfg["bootstrap_seed"]),
        min_days=int(eval_cfg["min_eval_sessions"]),
    )


def _comparison_gate_fields(
    key: str,
    primary_key: str,
    comp: Mapping[str, Any],
    evaluation: Mapping[str, Any],
    *,
    sufficient: bool,
    min_rel: float,
) -> dict[str, Any]:
    primary = key == primary_key
    model_name = str(comp.get("model", ""))
    model_calibration = str(
        evaluation.get(model_name, {}).get("calibration_status", "unknown")
    )
    rel = comp.get("mean_relative_improvement")
    lower = bool(comp.get("ci95_lower_positive", False))
    p_value = comp.get("p_value_one_sided")
    inconclusive = bool(comp.get("inconclusive", True))
    meets_min = bool(
        sufficient
        and rel is not None
        and float(rel) >= min_rel
        and lower
        and not inconclusive
    )
    adjusted_p = comp.get("exploratory_holm_adjusted_p_value")
    test_p = p_value if primary else adjusted_p
    significant = bool(
        test_p is not None and float(test_p) < 0.05 and not inconclusive
    )
    calibrated = model_calibration == "calibrated"
    reference_thresholds_met = bool(meets_min and significant and calibrated)
    return {
        "comparison": key,
        "comparison_role": comp["comparison_role"],
        "model": model_name,
        "model_calibration_status": model_calibration,
        "relative_improvement": rel,
        "ci95_lower": comp.get("ci_low"),
        "ci95_upper": comp.get("ci_high"),
        "ci95_lower_positive": lower,
        "p_value_one_sided": p_value,
        "holm_adjusted_p_value": comp.get("holm_adjusted_p_value"),
        "exploratory_holm_adjusted_p_value": adjusted_p,
        "statistically_significant_0_05": significant,
        "meets_min_improvement": meets_min,
        "meets_exploratory_reference_thresholds": bool(
            not primary and reference_thresholds_met
        ),
        "passes_primary_gate": bool(primary and reference_thresholds_met),
    }


def _raw_manifest_info(root: Path) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"raw_manifest_path": str(manifest_path), "raw_manifest_exists": False}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        manifest = {}
    files = manifest.get("files", {}) if isinstance(manifest, Mapping) else {}
    file_count = sum(len(item) for item in files.values()) if isinstance(files, Mapping) else 0
    return {
        "raw_manifest_path": str(manifest_path),
        "raw_manifest_exists": True,
        "raw_manifest_sha256": sha256_file(manifest_path),
        "raw_manifest_file_count": file_count,
    }


def _evaluate_fold(
    config: LoadedConfig,
    fold_id: str,
    fold: Mapping[str, Any],
    all_rows: Sequence[dict[str, Any]],
    sessions: Sequence[str],
    code_revision: str,
) -> dict[str, Any]:
    raw = config_raw(config)
    eval_cfg = raw["evaluation"]
    assert isinstance(eval_cfg, Mapping)
    data_cfg = raw["data"]
    assert isinstance(data_cfg, Mapping)
    embargo = int(data_cfg.get("validation_embargo_sessions", 1))
    role_sessions = _sessions_for_fold(fold, sessions, embargo=embargo)
    train_rows = _select_rows(all_rows, role_sessions["train"])
    cal_rows = _select_rows(all_rows, role_sessions["calibration"])
    eval_rows = _select_rows(all_rows, role_sessions["evaluation"])
    if not train_rows or not cal_rows or not eval_rows:
        raise ConfigError(
            f"fold {fold_id} missing rows: train={len(train_rows)} "
            f"calibration={len(cal_rows)} evaluation={len(eval_rows)}"
        )
    y_train = np.asarray([row["Y_H"] for row in train_rows], dtype=np.float64)
    pooled_b0_q = _empirical_quantiles(y_train)
    eval_assets = sorted({str(row["asset_id"]) for row in eval_rows})
    b0_pred = {
        "q10": np.zeros(len(eval_rows), dtype=np.float64),
        "q50": np.zeros(len(eval_rows), dtype=np.float64),
        "q90": np.zeros(len(eval_rows), dtype=np.float64),
    }
    b0_params: dict[str, list[float]] = {}
    for asset in eval_assets:
        asset_train = [row for row in train_rows if str(row["asset_id"]) == asset]
        asset_y = np.asarray([row["Y_H"] for row in asset_train], dtype=np.float64)
        q = _empirical_quantiles(asset_y) if asset_y.size >= 200 else pooled_b0_q
        b0_params[asset] = [float(value) for value in q]
        for index, row in enumerate(eval_rows):
            if str(row["asset_id"]) == asset:
                b0_pred["q10"][index] = q[0]
                b0_pred["q50"][index] = q[1]
                b0_pred["q90"][index] = q[2]

    def persistence_center(row: Mapping[str, Any]) -> float:
        rv6_mean = float(row.get("past_rv6_mean", float("nan")))
        if not math.isfinite(rv6_mean):
            rv6_mean = float(row["features"]["rv12"]) / 6.0
        expected_variance = max(HORIZON_STEPS * rv6_mean, RV_FLOOR)
        return math.log(expected_variance)

    train_centers = np.asarray([persistence_center(row) for row in train_rows])
    pooled_residuals = y_train - train_centers
    residual_q_by_asset: dict[str, np.ndarray] = {}
    for asset in eval_assets:
        asset_residuals = np.asarray(
            [
                float(row["Y_H"]) - persistence_center(row)
                for row in train_rows
                if str(row["asset_id"]) == asset
            ],
            dtype=np.float64,
        )
        residual_q_by_asset[asset] = (
            _empirical_quantiles(asset_residuals)
            if asset_residuals.size >= 200
            else _empirical_quantiles(pooled_residuals)
        )
    b1_pred = {
        "q10": np.zeros(len(eval_rows), dtype=np.float64),
        "q50": np.zeros(len(eval_rows), dtype=np.float64),
        "q90": np.zeros(len(eval_rows), dtype=np.float64),
    }
    for index, row in enumerate(eval_rows):
        center = persistence_center(row)
        q = residual_q_by_asset[str(row["asset_id"])]
        b1_pred["q10"][index] = center + q[0]
        b1_pred["q50"][index] = center + q[1]
        b1_pred["q90"][index] = center + q[2]

    def ewma_center(row: Mapping[str, Any]) -> float:
        variance = max(float(row.get("ewma_variance", 0.0)), RV_FLOOR / HORIZON_STEPS)
        return math.log(max(HORIZON_STEPS * variance, RV_FLOOR))

    ewma_train_centers = np.asarray([ewma_center(row) for row in train_rows])
    ewma_pooled_residuals = y_train - ewma_train_centers
    ewma_residual_q_by_asset: dict[str, np.ndarray] = {}
    for asset in eval_assets:
        asset_residuals = np.asarray(
            [
                float(row["Y_H"]) - ewma_center(row)
                for row in train_rows
                if str(row["asset_id"]) == asset
            ],
            dtype=np.float64,
        )
        ewma_residual_q_by_asset[asset] = (
            _empirical_quantiles(asset_residuals)
            if asset_residuals.size >= 200
            else _empirical_quantiles(ewma_pooled_residuals)
        )
    b1_ewma_pred = {
        "q10": np.zeros(len(eval_rows), dtype=np.float64),
        "q50": np.zeros(len(eval_rows), dtype=np.float64),
        "q90": np.zeros(len(eval_rows), dtype=np.float64),
    }
    for index, row in enumerate(eval_rows):
        center = ewma_center(row)
        q = ewma_residual_q_by_asset[str(row["asset_id"])]
        b1_ewma_pred["q10"][index] = center + q[0]
        b1_ewma_pred["q50"][index] = center + q[1]
        b1_ewma_pred["q90"][index] = center + q[2]
    train_cfg = raw["train"]
    assert isinstance(train_cfg, Mapping)
    model_seed = int(train_cfg.get("final_seed", 42))
    b2_price_pred, b2_price_params = _fit_residual_ridge(
        train_rows, cal_rows, eval_rows, PRICE_ONLY_FEATURES
    )
    b2_no_greek_pred, b2_no_greek_params = _fit_residual_ridge(
        train_rows, cal_rows, eval_rows, NO_GREEK_FEATURES
    )
    b2_full_pred, b2_full_params = _fit_residual_ridge(
        train_rows, cal_rows, eval_rows, FEATURE_NAMES
    )
    gbr_price_pred, gbr_price_params = _fit_quantile_gbr(
        train_rows,
        cal_rows,
        eval_rows,
        PRICE_ONLY_FEATURES,
        seed=model_seed,
    )
    gbr_no_greek_pred, gbr_no_greek_params = _fit_quantile_gbr(
        train_rows,
        cal_rows,
        eval_rows,
        NO_GREEK_FEATURES,
        seed=model_seed,
    )
    gbr_full_pred, gbr_full_params = _fit_quantile_gbr(
        train_rows,
        cal_rows,
        eval_rows,
        FEATURE_NAMES,
        seed=model_seed,
    )
    evaluation: dict[str, Any] = {
        "B0_unconditional": _evaluate_model("B0_unconditional", eval_rows, b0_pred),
        "B1_persistence": _evaluate_model("B1_persistence", eval_rows, b1_pred),
        "B1_ewma": _evaluate_model("B1_ewma", eval_rows, b1_ewma_pred),
        "B2_ridge_price_only": _evaluate_model(
            "B2_ridge_price_only", eval_rows, b2_price_pred
        ),
        "B2_ridge_no_greek": _evaluate_model(
            "B2_ridge_no_greek", eval_rows, b2_no_greek_pred
        ),
        "B2_ridge_full": _evaluate_model("B2_ridge_full", eval_rows, b2_full_pred),
        "B2_gbr_price_only": _evaluate_model(
            "B2_gbr_price_only", eval_rows, gbr_price_pred
        ),
        "B2_gbr_no_greek": _evaluate_model(
            "B2_gbr_no_greek", eval_rows, gbr_no_greek_pred
        ),
        "B2_gbr_full": _evaluate_model("B2_gbr_full", eval_rows, gbr_full_pred),
    }
    daily = {name: item["daily_loss_series"] for name, item in evaluation.items()}
    comparison_specs = {
        "B2_ridge_no_greek_vs_B2_ridge_price_only": (
            "B2_ridge_price_only",
            "B2_ridge_no_greek",
        ),
        "B2_ridge_full_vs_B2_ridge_no_greek": (
            "B2_ridge_no_greek",
            "B2_ridge_full",
        ),
        "B2_ridge_full_vs_B2_ridge_price_only": (
            "B2_ridge_price_only",
            "B2_ridge_full",
        ),
        "B2_ridge_full_vs_B1_persistence": (
            "B1_persistence",
            "B2_ridge_full",
        ),
        "B2_ridge_full_vs_B1_ewma": (
            "B1_ewma",
            "B2_ridge_full",
        ),
        "B2_ridge_price_only_vs_B1_persistence": (
            "B1_persistence",
            "B2_ridge_price_only",
        ),
        "B2_gbr_no_greek_vs_B2_gbr_price_only": (
            "B2_gbr_price_only",
            "B2_gbr_no_greek",
        ),
        "B2_gbr_full_vs_B2_gbr_no_greek": (
            "B2_gbr_no_greek",
            "B2_gbr_full",
        ),
        "B2_gbr_full_vs_B2_gbr_price_only": (
            "B2_gbr_price_only",
            "B2_gbr_full",
        ),
        "B2_gbr_full_vs_B1_persistence": (
            "B1_persistence",
            "B2_gbr_full",
        ),
        "B2_gbr_full_vs_B1_ewma": (
            "B1_ewma",
            "B2_gbr_full",
        ),
    }
    primary_key = "B2_ridge_no_greek_vs_B2_ridge_price_only"
    comparisons: dict[str, Any] = {}
    p_values: dict[str, float] = {}
    for key, (baseline_name, model_name) in comparison_specs.items():
        result = _compare(daily[baseline_name], daily[model_name], eval_cfg)
        comparisons[key] = {
            "baseline": baseline_name,
            "model": model_name,
            **result,
        }
        if result.get("p_value_one_sided") is not None:
            p_values[key] = float(result["p_value_one_sided"])
    exploratory_p = {
        key: value for key, value in p_values.items() if key != primary_key
    }
    exploratory_holm = holm_correction(exploratory_p) if exploratory_p else {}
    for key, comparison in comparisons.items():
        if key == primary_key:
            comparison["comparison_role"] = "primary_h1"
            comparison["holm_adjusted_p_value"] = comparison.get("p_value_one_sided")
            comparison["holm_family_size"] = 1
        else:
            comparison["comparison_role"] = "exploratory"
            comparison["exploratory_holm_adjusted_p_value"] = exploratory_holm.get(
                key, {}
            ).get("adjusted_p_value")
    eval_days = max(int(item["day_count"]) for item in evaluation.values())
    min_days = int(eval_cfg["min_eval_sessions"])
    sufficient = eval_days >= min_days
    min_rel = float(eval_cfg.get("primary_min_rel_improvement", 0.02))

    def _gate_fields(key: str) -> dict[str, Any]:
        return _comparison_gate_fields(
            key,
            primary_key,
            comparisons[key],
            evaluation,
            sufficient=sufficient,
            min_rel=min_rel,
        )

    h1 = _gate_fields(primary_key)
    h2 = _gate_fields("B2_ridge_full_vs_B2_ridge_no_greek")
    combined = _gate_fields("B2_ridge_full_vs_B2_ridge_price_only")
    gbr_h1 = _gate_fields("B2_gbr_no_greek_vs_B2_gbr_price_only")
    gbr_h2 = _gate_fields("B2_gbr_full_vs_B2_gbr_no_greek")
    gbr_combined = _gate_fields("B2_gbr_full_vs_B2_gbr_price_only")
    uncalibrated_models = [
        name
        for name, item in evaluation.items()
        if item.get("calibration_status") == "uncalibrated"
    ]
    calibration_primary = {
        name: {
            "coverage_q10_q90": evaluation[name]["coverage_q10_q90"],
            "calibration_status": evaluation[name]["calibration_status"],
        }
        for name in (
            "B1_persistence",
            "B1_ewma",
            "B2_ridge_price_only",
            "B2_ridge_no_greek",
            "B2_ridge_full",
            "B2_gbr_price_only",
            "B2_gbr_no_greek",
            "B2_gbr_full",
        )
    }
    b1_beats_b2_full = bool(
        evaluation["B1_persistence"]["pinball_loss"]
        < evaluation["B2_ridge_full"]["pinball_loss"]
    )
    b1_ewma_beats_b2_full = bool(
        evaluation["B1_ewma"]["pinball_loss"]
        < evaluation["B2_ridge_full"]["pinball_loss"]
    )
    b1_beats_b2_gbr_full = bool(
        evaluation["B1_persistence"]["pinball_loss"]
        < evaluation["B2_gbr_full"]["pinball_loss"]
    )
    b1_ewma_beats_b2_gbr_full = bool(
        evaluation["B1_ewma"]["pinball_loss"]
        < evaluation["B2_gbr_full"]["pinball_loss"]
    )
    split_sha256 = canonical_json_sha256(
        {
            "fold": fold_id,
            "train": list(role_sessions["train"]),
            "calibration": list(role_sessions["calibration"]),
            "evaluation": list(role_sessions["evaluation"]),
        }
    )
    missingness = {
        name: float(
            np.mean(
                [
                    not np.isfinite(float(row["features"].get(name, float("nan"))))
                    for row in _select_rows(
                        all_rows,
                        role_sessions["train"]
                        + role_sessions["calibration"]
                        + role_sessions["evaluation"],
                    )
                ]
            )
        )
        for name in FEATURE_NAMES
    }
    status = "EVALUATED" if sufficient else "INCONCLUSIVE"
    gate_status = (
        "DEV_PENDING_INDEPENDENT_REVIEW" if sufficient else "INCONCLUSIVE_INSUFFICIENT_DAYS"
    )
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "status": status,
        "gate_status": gate_status,
        "fold": fold_id,
        "synthetic": False,
        "restricted_data_study": True,
        "rights_scope_id": "theta_v3-operator-authorized-local-2026-12-28",
        "scientific_pass": False,
        "g0_claimed": False,
        "g1_claimed": False,
        "g2_claimed": False,
        "config_sha256": config.sha256,
        "code_revision": code_revision,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": _environment(),
        "assets": sorted({str(row["asset_id"]) for row in eval_rows}),
        "sessions": {
            role: list(role_sessions[role])
            for role in ("train", "calibration", "evaluation")
        },
        "validation_session_count": len(role_sessions["validation"]),
        "validation_used_for_tuning": False,
        "split_sha256": split_sha256,
        "embargo_applied": bool(embargo > 0),
        "embargo_sessions": embargo,
        "embargo_policy": (
            f"{embargo} leading XNYS session(s) excluded from validation, "
            "calibration and evaluation roles; train keeps all sessions"
        ),
        "row_counts": {
            "train": len(train_rows),
            "calibration": len(cal_rows),
            "evaluation": len(eval_rows),
        },
        "evaluation_day_count": eval_days,
        "min_eval_sessions": min_days,
        "sufficient_sample": sufficient,
        "feature_names": list(FEATURE_NAMES),
        "price_only_feature_names": list(PRICE_ONLY_FEATURES),
        "iv_feature_names": list(IV_FEATURES),
        "quote_feature_names": list(QUOTE_FEATURES),
        "greek_feature_names": list(GREEK_FEATURES),
        "no_greek_feature_names": list(NO_GREEK_FEATURES),
        "feature_missingness": missingness,
        "baseline_params": {
            "b0_train_quantiles_by_asset": b0_params,
            "b1_persistence_center": (
                "log(max(6 * mean(last 6 squared 5m returns), 1e-12))"
            ),
            "b1_ewma_lambda": 0.94,
            "b1_residual_quantiles": (
                "per-asset train residual quantiles; pooled fallback when n<200"
            ),
            "b2_ridge": {
                "price_only": b2_price_params,
                "no_greek": b2_no_greek_params,
                "full": b2_full_params,
                "feature_medians": "per-asset train only",
            },
            "b2_gbr": {
                "price_only": gbr_price_params,
                "no_greek": gbr_no_greek_params,
                "full": gbr_full_params,
            },
            "restricted_baseline_suite": (
                "B0, B1 persistence/EWMA, B2 ridge and B2 HistGB quantile GBR "
                "for price-only/no-Greek/full; B3 and JEPA are not evaluated in "
                "this restricted study"
            ),
        },
        "calibration_primary": calibration_primary,
        "uncalibrated_models": uncalibrated_models,
        "b1_persistence_beats_b2_full": b1_beats_b2_full,
        "b1_ewma_beats_b2_full": b1_ewma_beats_b2_full,
        "b1_persistence_beats_b2_gbr_full": b1_beats_b2_gbr_full,
        "b1_ewma_beats_b2_gbr_full": b1_ewma_beats_b2_gbr_full,
        "target": {
            "name": "Y_6",
            "definition": "ln(max(sum(6 future 5m log-return^2), 1e-12)) same-session",
            "underlying_source": "option-Greek underlying_price observations (not OHLCV)",
            "horizon_steps": HORIZON_STEPS,
        },
        "evaluation": evaluation,
        "comparisons": comparisons,
        "primary_family": {
            "hypotheses": ["H1"],
            "comparison": primary_key,
            "holm_family_size": 1,
            "note": (
                "H3/JEPA is not evaluated in this restricted baseline study; "
                "other comparisons are exploratory"
            ),
        },
        "multiple_comparisons": exploratory_holm,
        "primary_min_rel_improvement": min_rel,
        "h1_quotes_iv_increment": h1,
        "h2_greek_increment": h2,
        "full_vs_price_only": combined,
        "gbr_h1_quotes_iv_increment": gbr_h1,
        "gbr_h2_greek_increment": gbr_h2,
        "gbr_full_vs_price_only": gbr_combined,
        "limitations": [
            "restricted study on option-Greek underlying_price observations, "
            "not verified OHLCV bars",
            "provider publication/availability timestamps are not supplied; "
            "event timestamps treated as available",
            "early-close provider rows after exchange close are filtered using XNYS "
            "session bounds; same-session expiration excluded per config",
            "first-order Greeks only with strike_range=2 (4 near-ATM strikes per "
            "expiration); second-order Greeks require PROFESSIONAL subscription",
            "stock intraday endpoints denied under FREE stock subscription; "
            "quote fields use Greek-endpoint bid/ask (verified equal on overlap)",
            "no volume/OI full-chain completeness claim; OI matched only when "
            "observed timestamp is at or before session open",
            "restricted baseline suite omits B3/JEPA; primary H1 is the matched "
            "ridge ablation and does not prove value over B1",
            "central-80% coverage is row-pooled (not dependence-aware); "
            "coverage outside 0.75-0.85 marks the model uncalibrated",
            "no sealed holdout F access, no G0/G1/G2 claim, no tuning on evaluation sessions",
        ],
        "notes": [
            "all data local under ignored data/real_research_raw; raw records not embedded",
            "configured embargo session count applied to validation/calibration/evaluation",
            "B0 uses per-asset train quantiles (pooled fallback if n<200); "
            "B1 persistence/EWMA use per-asset train residual quantiles",
            "B2 ridge is per-asset: point fit on train, per-asset residual quantiles "
            "on calibration sessions",
            "B2 HistGB quantile GBR is per-asset with conformal calibration on "
            "calibration sessions",
            "feature set v2 adds log volatility persistence, IV term slope, IV skew "
            "and IV dispersion; all medians/scalers train-only",
            "paired block bootstrap uses configured block length, resamples, seed "
            "and min_eval_sessions",
            "primary H1 gate requires >=2% improvement, positive 95% CI lower bound "
            "and one-sided p<0.05; other comparisons are exploratory",
            "if B1 persistence/EWMA beats B2 models, that negative result is preserved",
            "scientific_pass remains false pending independent review",
        ],
    }
    report["report_hash"] = canonical_json_sha256(report)
    out_dir = config.artifact_dir / "real_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{fold_id}_evaluation.json"
    atomic_write_json(report_path, report, canonical=True)
    report["report_path"] = str(report_path)
    return report


def _expected_sessions(bounds: Sequence[Any]) -> list[str]:
    start = date.fromisoformat(str(bounds[0]))
    end = date.fromisoformat(str(bounds[1]))
    return [session.isoformat() for session in trading_sessions(start, end - timedelta(days=1))]


def run_real_pilot(
    config: LoadedConfig,
    *,
    raw_root: str | Path = "data/real_research_raw",
    folds: Sequence[str] | str | None = None,
    assets: tuple[str, ...] = ("SPY", "QQQ", "NVDA"),
) -> dict[str, Any]:
    if folds is None:
        raw_cfg = config_raw(config)
        evaluation_cfg = raw_cfg["evaluation"]
        assert isinstance(evaluation_cfg, Mapping)
        sealed = str(evaluation_cfg.get("sealed_holdout", "F"))
        fold_ids = [
            str(item["id"])
            for item in evaluation_cfg["folds"]
            if isinstance(item, Mapping) and str(item.get("id")) != sealed
        ]
    else:
        fold_ids = (
            [item.strip() for item in folds.split(",") if item.strip()]
            if isinstance(folds, str)
            else [str(item).strip() for item in folds if str(item).strip()]
        )
    if not fold_ids:
        raise ConfigError("at least one fold is required")
    specs = _fold_specs(config, fold_ids)
    root = Path(raw_root)
    if not root.is_absolute():
        root = (config.root / root).resolve()
    if not root.is_dir():
        raise ConfigError(f"real research raw root missing: {root}")
    sessions: list[str] = []
    session_set: set[str] = set()
    missing_sessions: list[str] = []
    for fold in specs.values():
        for role in ("train", "validation", "calibration", "evaluation"):
            for session in _expected_sessions(fold[role]):
                if session in session_set:
                    continue
                session_set.add(session)
                if _covered_session(root, session, assets):
                    sessions.append(session)
                else:
                    missing_sessions.append(session)
    if missing_sessions:
        raise ConfigError(
            f"missing raw coverage for {len(missing_sessions)} required sessions: "
            f"{missing_sessions[:5]}"
        )
    sessions.sort()
    if not sessions:
        raise ConfigError("no complete raw sessions available for selected folds")
    code_revision = _code_revision(config.root)
    raw = config_raw(config)
    data_cfg = raw["data"]
    assert isinstance(data_cfg, Mapping)
    exclude_session_expiration = bool(
        data_cfg.get("exclude_session_expiration", True)
    )
    all_rows: list[dict[str, Any]] = []
    load_tasks = [(session, asset) for session in sessions for asset in assets]

    def _load_task(task: tuple[str, str]) -> list[dict[str, Any]]:
        session, asset = task
        return build_real_pilot_rows(
            root,
            asset,
            session,
            exclude_session_expiration=exclude_session_expiration,
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        for rows_for_task in executor.map(_load_task, load_tasks):
            all_rows.extend(rows_for_task)
    if not all_rows:
        raise ConfigError("no real research rows constructed")

    fold_reports: dict[str, Any] = {}
    for fold_id in fold_ids:
        fold_reports[fold_id] = _evaluate_fold(
            config, fold_id, specs[fold_id], all_rows, sessions, code_revision
        )
    raw = config_raw(config)
    eval_cfg = raw["evaluation"]
    assert isinstance(eval_cfg, Mapping)
    min_positive = int(eval_cfg.get("min_positive_dev_folds", 2))
    all_sufficient = all(
        bool(item.get("sufficient_sample")) for item in fold_reports.values()
    )
    positive_folds = sum(
        1
        for item in fold_reports.values()
        if bool(item.get("h1_quotes_iv_increment", {}).get("passes_primary_gate"))
    )
    gbr_exploratory_reference_folds = sum(
        1
        for item in fold_reports.values()
        if bool(
            item.get("gbr_h1_quotes_iv_increment", {}).get(
                "meets_exploratory_reference_thresholds"
            )
        )
    )
    dev_gate_met = bool(all_sufficient and positive_folds >= min_positive)
    if all_sufficient:
        status = "DEV_GATE_MET_PENDING_REVIEW" if dev_gate_met else "DEV_GATE_NOT_MET"
        gate_status = status
    else:
        status = "INCONCLUSIVE"
        gate_status = "INCONCLUSIVE_INSUFFICIENT_DAYS"
    manifest_info = _raw_manifest_info(root)
    descriptor: dict[str, Any] = {
        "schema_version": "1.0",
        "status": status,
        "gate_status": gate_status,
        "synthetic": False,
        "restricted_data_study": True,
        "rights_scope_id": "theta_v3-operator-authorized-local-2026-12-28",
        "scientific_pass": False,
        "g0_claimed": False,
        "g1_claimed": False,
        "g2_claimed": False,
        "config_sha256": config.sha256,
        "code_revision": code_revision,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": _environment(),
        "raw_root": str(root),
        **manifest_info,
        "assets": list(assets),
        "fold_ids": fold_ids,
        "fold_summaries": {
            fold_id: {
                "status": report["status"],
                "gate_status": report["gate_status"],
                "sufficient_sample": report["sufficient_sample"],
                "evaluation_day_count": report["evaluation_day_count"],
                "row_counts": report["row_counts"],
                "split_sha256": report["split_sha256"],
                "embargo_sessions": report["embargo_sessions"],
                "h1_quotes_iv_increment": report["h1_quotes_iv_increment"],
                "h2_greek_increment": report["h2_greek_increment"],
                "full_vs_price_only": report["full_vs_price_only"],
                "gbr_h1_quotes_iv_increment": report[
                    "gbr_h1_quotes_iv_increment"
                ],
                "gbr_h2_greek_increment": report["gbr_h2_greek_increment"],
                "gbr_full_vs_price_only": report["gbr_full_vs_price_only"],
                "calibration_primary": report["calibration_primary"],
                "uncalibrated_models": report["uncalibrated_models"],
                "b1_persistence_beats_b2_full": report[
                    "b1_persistence_beats_b2_full"
                ],
                "b1_ewma_beats_b2_full": report["b1_ewma_beats_b2_full"],
                "b1_persistence_beats_b2_gbr_full": report[
                    "b1_persistence_beats_b2_gbr_full"
                ],
                "b1_ewma_beats_b2_gbr_full": report[
                    "b1_ewma_beats_b2_gbr_full"
                ],
                "report_path": report["report_path"],
                "report_hash": report["report_hash"],
            }
            for fold_id, report in fold_reports.items()
        },
        "fold_reports": fold_reports,
        "all_folds_sufficient": all_sufficient,
        "positive_dev_folds": positive_folds,
        "gbr_exploratory_reference_folds": gbr_exploratory_reference_folds,
        "min_positive_dev_folds": min_positive,
        "dev_gate_met": dev_gate_met,
        "calibration_failures": {
            fold_id: report["uncalibrated_models"]
            for fold_id, report in fold_reports.items()
            if report["uncalibrated_models"]
        },
        "b1_dominance_folds": sum(
            1
            for item in fold_reports.values()
            if item.get("b1_persistence_beats_b2_full")
        ),
        "limitations": [
            "restricted study on option-Greek underlying_price observations, "
            "not verified OHLCV bars",
            "provider publication/availability timestamps are not supplied; "
            "event timestamps treated as available",
            "early-close provider rows after exchange close are filtered using XNYS "
            "session bounds; same-session expiration excluded per config",
            "first-order Greeks only with strike_range=2 (4 near-ATM strikes per "
            "expiration); second-order Greeks require PROFESSIONAL subscription",
            "stock intraday endpoints denied under FREE stock subscription; "
            "quote fields use Greek-endpoint bid/ask (verified equal on overlap)",
            "restricted baseline suite omits B2 quantile GBR/B3/JEPA; H1 is a "
            "matched ridge ablation and does not prove value over B1",
            "B1 persistence/EWMA dominance and uncalibrated models are preserved "
            "in fold summaries rather than hidden",
            "no G0/G1/G2 claim; scientific_pass remains false pending independent review",
            "sealed holdout F not accessed",
        ],
        "notes": [
            "configured embargo session count is applied to non-train roles",
            "primary H1 gate requires >=2% improvement, positive 95% CI lower bound "
            "and one-sided p<0.05; H3/JEPA is not evaluated",
            "reports include code revision, clock, environment, split hash and "
            "raw manifest hash; raw records are not embedded",
        ],
    }
    descriptor["report_hash"] = canonical_json_sha256(descriptor)
    out_dir = config.artifact_dir / "real_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "pilot_report.json"
    atomic_write_json(report_path, descriptor, canonical=True)
    return {**descriptor, "report_path": str(report_path)}


def _covered_session(root: Path, session: str, assets: Sequence[str]) -> bool:
    day_dir = root / session
    required = [
        day_dir / f"{asset}_{kind}.csv.gz"
        for asset in assets
        for kind in ("greeks", "open_interest")
    ]
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


__all__ = [
    "FEATURE_NAMES",
    "NO_GREEK_FEATURES",
    "PRICE_ONLY_FEATURES",
    "build_real_pilot_rows",
    "run_real_pilot",
]
