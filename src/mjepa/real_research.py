"""Restricted real-data exploratory pilot using local ThetaData SDK raw files.

This is an explicitly labelled exploratory research smoke on option-derived
underlying price observations (no fabricated OHLCV/volume). It is not a G0/G1/G2
claim and does not use a sealed holdout.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import config_raw
from .evaluation.bootstrap import paired_block_bootstrap
from .evaluation.metrics import aggregate_daily_asset_equal, interval_coverage, interval_width
from .exceptions import ConfigError
from .provenance import atomic_write_json, canonical_json_sha256
from .types import LoadedConfig

FEATURE_NAMES: tuple[str, ...] = (
    "r1",
    "r3",
    "r6",
    "rv12",
    "iv_median",
    "iv_atm",
    "iv_change_6",
    "spread_rel_median",
    "quote_valid_frac",
    "delta_abs_median",
    "theta_abs_median",
    "vega_median",
    "log_oi_sum",
    "n_contracts",
)
PRICE_ONLY_FEATURES = ("r1", "r3", "r6", "rv12")
SESSIONS_TRAIN = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08")
SESSIONS_CALIBRATION = ("2024-01-09",)
SESSIONS_EVALUATION = ("2024-01-10", "2024-01-11", "2024-01-12", "2024-01-16")
HORIZON_STEPS = 6
LOOKBACK_STEPS = 12
RV_FLOOR = 1e-12


def _load_session_frames(
    raw_root: Path, asset: str, session: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    day_dir = raw_root / session
    paths = {
        "quotes": day_dir / f"{asset}_quotes.csv.gz",
        "greeks": day_dir / f"{asset}_greeks.csv.gz",
        "oi": day_dir / f"{asset}_open_interest.csv.gz",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ConfigError(f"missing raw research files: {missing}")
    quotes = pd.read_csv(paths["quotes"])
    greeks = pd.read_csv(paths["greeks"])
    oi = pd.read_csv(paths["oi"])
    for frame in (quotes, greeks, oi):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        if frame["timestamp"].isna().any():
            raise ConfigError("raw research file contains invalid timestamp")
    return quotes, greeks, oi


def _option_features_by_timestamp(
    quotes: pd.DataFrame, greeks: pd.DataFrame, oi: pd.DataFrame
) -> dict[pd.Timestamp, dict[str, float]]:
    key = ["symbol", "expiration", "strike", "right", "timestamp"]
    greeks_small = greeks.drop_duplicates(key)[
        key
        + [
            "implied_vol",
            "delta",
            "theta",
            "vega",
            "rho",
            "underlying_timestamp",
            "underlying_price",
        ]
    ]
    merged = quotes.merge(greeks_small, on=key, how="inner")
    oi_small = oi.drop_duplicates(["symbol", "expiration", "strike", "right"]).copy()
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
    # Quote/greek bid/ask columns collide; prefer quote columns when suffixed.
    quote_bid = "bid_x" if "bid_x" in merged.columns else "bid"
    quote_ask = "ask_x" if "ask_x" in merged.columns else "ask"
    merged["q_bid"] = pd.to_numeric(merged[quote_bid], errors="coerce")
    merged["q_ask"] = pd.to_numeric(merged[quote_ask], errors="coerce")
    merged["mid"] = 0.5 * (merged["q_bid"] + merged["q_ask"])
    merged["spread_rel"] = (merged["q_ask"] - merged["q_bid"]) / merged["mid"]
    merged["valid_quote"] = (
        (merged["q_bid"] > 0)
        & (merged["q_ask"] >= merged["q_bid"])
        & (merged["mid"] > 0)
    )
    merged["abs_delta"] = pd.to_numeric(merged["delta"], errors="coerce").abs()
    merged["iv"] = pd.to_numeric(merged["implied_vol"], errors="coerce")
    merged["theta_num"] = pd.to_numeric(merged["theta"], errors="coerce")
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
        theta = valid["theta_num"].abs()
        theta_good = theta[np.isfinite(theta)]
        vega = valid["vega_num"]
        vega_good = vega[np.isfinite(vega)]
        by_ts[ts] = {
            "iv_median": float(iv_good.median()) if len(iv_good) else float("nan"),
            "iv_atm": float(atm_good.median())
            if len(atm_good)
            else (float(iv_good.median()) if len(iv_good) else float("nan")),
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
    raw_root: Path, asset: str, session: str
) -> list[dict[str, Any]]:
    quotes, greeks, oi = _load_session_frames(raw_root, asset, session)
    underlying = _underlying_series(greeks)
    timestamps = list(underlying.index)
    prices = underlying.to_numpy(dtype=np.float64)
    log_returns = np.diff(np.log(prices))
    option_features = _option_features_by_timestamp(quotes, greeks, oi)
    rows: list[dict[str, Any]] = []
    for index in range(LOOKBACK_STEPS, len(timestamps) - HORIZON_STEPS):
        ts = pd.Timestamp(timestamps[index])
        # Returns ending at decision time (indices index-1 ... index-1).
        window = log_returns[index - LOOKBACK_STEPS : index]
        if window.shape[0] != LOOKBACK_STEPS:
            continue
        future = log_returns[index : index + HORIZON_STEPS]
        if future.shape[0] != HORIZON_STEPS:
            continue
        r_h = float(np.sum(future))
        rv_h = float(np.sum(future * future))
        y_h = math.log(max(rv_h, RV_FLOOR))
        features = {
            "r1": float(log_returns[index - 1]),
            "r3": float(np.sum(log_returns[index - 3 : index])),
            "r6": float(np.sum(log_returns[index - 6 : index])),
            "rv12": float(np.sum(window * window)),
        }
        opt = option_features.get(ts, {})
        for name in FEATURE_NAMES[4:]:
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
    medians: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    x_train, medians = _prepare_matrix(train_rows, feature_names, medians)
    x_cal, _ = _prepare_matrix(calibration_rows, feature_names, medians)
    x_eval, _ = _prepare_matrix(evaluation_rows, feature_names, medians)
    mean = np.mean(x_train, axis=0)
    scale = np.std(x_train, axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    y_train = np.asarray([row["Y_H"] for row in train_rows], dtype=np.float64)
    model = Ridge(alpha=1.0)
    model.fit((x_train - mean) / scale, y_train)
    cal_pred = model.predict((x_cal - mean) / scale)
    y_cal = np.asarray([row["Y_H"] for row in calibration_rows], dtype=np.float64)
    residuals = y_cal - cal_pred
    residual_q = _empirical_quantiles(residuals)
    pred = model.predict((x_eval - mean) / scale)
    predictions = {
        "q10": pred + residual_q[0],
        "q50": pred + residual_q[1],
        "q90": pred + residual_q[2],
    }
    return predictions, medians


def _evaluate_model(
    model_name: str,
    rows: list[dict[str, Any]],
    predictions: dict[str, np.ndarray],
    baseline_daily: dict[str, float] | None = None,
    config: LoadedConfig | None = None,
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
    comparison: dict[str, Any] | None = None
    if baseline_daily is not None and config is not None:
        eval_cfg = config_raw(config)["evaluation"]
        assert isinstance(eval_cfg, Mapping)
        comparison = paired_block_bootstrap(
            baseline_daily,
            daily,
            block_length=int(eval_cfg["bootstrap_days"]),
            resamples=int(eval_cfg["bootstrap_resamples"]),
            seed=int(eval_cfg["bootstrap_seed"]),
            min_days=int(eval_cfg["min_eval_sessions"]),
        )
    return {
        "model": model_name,
        "rows": len(joined),
        "day_count": aggregated["day_count"],
        "asset_day_count": aggregated["asset_day_count"],
        "pinball_loss": aggregated["loss"],
        "coverage_q10_q90": coverage if joined else None,
        "interval_width_mean": width if joined else None,
        "daily": aggregated["daily"],
        "daily_loss_series": daily,
        "paired_comparison": comparison,
    }


def run_real_pilot(
    config: LoadedConfig,
    *,
    raw_root: str | Path = "data/real_research_raw",
    assets: tuple[str, ...] = ("SPY", "QQQ", "NVDA"),
) -> dict[str, Any]:
    root = Path(raw_root)
    if not root.is_absolute():
        root = (config.root / root).resolve()
    if not root.is_dir():
        raise ConfigError(f"real research raw root missing: {root}")
    all_rows: list[dict[str, Any]] = []
    raw_hashes: dict[str, str] = {}
    for session in (*SESSIONS_TRAIN, *SESSIONS_CALIBRATION, *SESSIONS_EVALUATION):
        for asset in assets:
            all_rows.extend(build_real_pilot_rows(root, asset, session))
            for kind in ("quotes", "greeks", "open_interest"):
                path = root / session / f"{asset}_{kind}.csv.gz"
                raw_hashes[f"{session}/{asset}_{kind}"] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    if not all_rows:
        raise ConfigError("no real pilot rows constructed")
    train_rows = [row for row in all_rows if row["session_date"] in SESSIONS_TRAIN]
    cal_rows = [row for row in all_rows if row["session_date"] in SESSIONS_CALIBRATION]
    eval_rows = [row for row in all_rows if row["session_date"] in SESSIONS_EVALUATION]
    if not train_rows or not cal_rows or not eval_rows:
        raise ConfigError("real pilot rows missing a required chronological role")

    y_train = np.asarray([row["Y_H"] for row in train_rows], dtype=np.float64)
    b0_q = _empirical_quantiles(y_train)
    b0_pred = {
        "q10": np.full(len(eval_rows), b0_q[0]),
        "q50": np.full(len(eval_rows), b0_q[1]),
        "q90": np.full(len(eval_rows), b0_q[2]),
    }

    def persistence_center(row: Mapping[str, Any]) -> float:
        return math.log(max(float(row["features"]["rv12"]) / 2.0, RV_FLOOR))

    train_centers = np.asarray([persistence_center(row) for row in train_rows])
    residual_q = _empirical_quantiles(y_train - train_centers)
    eval_centers = np.asarray([persistence_center(row) for row in eval_rows])
    b1_pred = {
        "q10": eval_centers + residual_q[0],
        "q50": eval_centers + residual_q[1],
        "q90": eval_centers + residual_q[2],
    }

    full_medians = np.nanmedian(
        np.asarray(
            [
                [float(row["features"].get(name, float("nan"))) for name in FEATURE_NAMES]
                for row in train_rows
            ],
            dtype=np.float64,
        ),
        axis=0,
    )
    full_medians = np.where(np.isfinite(full_medians), full_medians, 0.0)
    price_medians = full_medians[:4]
    b2_price_pred, _ = _fit_residual_ridge(
        train_rows,
        cal_rows,
        eval_rows,
        PRICE_ONLY_FEATURES,
        price_medians,
    )
    b2_full_pred, _ = _fit_residual_ridge(
        train_rows,
        cal_rows,
        eval_rows,
        FEATURE_NAMES,
        full_medians,
    )
    evaluation: dict[str, Any] = {}
    b2_price_result = _evaluate_model(
        "B2_ridge_price_only", eval_rows, b2_price_pred, config=config
    )
    evaluation["B0_unconditional"] = _evaluate_model(
        "B0_unconditional", eval_rows, b0_pred, config=config
    )
    evaluation["B1_persistence"] = _evaluate_model(
        "B1_persistence", eval_rows, b1_pred, config=config
    )
    evaluation["B2_ridge_price_only"] = b2_price_result
    evaluation["B2_ridge_full"] = _evaluate_model(
        "B2_ridge_full",
        eval_rows,
        b2_full_pred,
        baseline_daily=b2_price_result["daily_loss_series"],
        config=config,
    )
    missingness = {
        name: float(
            np.mean(
                [
                    not np.isfinite(float(row["features"].get(name, float("nan"))))
                    for row in all_rows
                ]
            )
        )
        for name in FEATURE_NAMES
    }
    report = {
        "schema_version": "1.0",
        "status": "INCONCLUSIVE",
        "gate_status": "REAL_RESTRICTED_EXPLORATORY_SMOKE",
        "restricted_data_study": True,
        "synthetic": False,
        "rights_scope_id": "theta_v3-operator-authorized-local-2026-12-28",
        "scientific_pass": False,
        "g0_claimed": False,
        "g1_claimed": False,
        "g2_claimed": False,
        "raw_root": str(root),
        "raw_files_sha256": raw_hashes,
        "assets": list(assets),
        "sessions": {
            "train": list(SESSIONS_TRAIN),
            "calibration": list(SESSIONS_CALIBRATION),
            "evaluation": list(SESSIONS_EVALUATION),
        },
        "row_counts": {
            "total": len(all_rows),
            "train": len(train_rows),
            "calibration": len(cal_rows),
            "evaluation": len(eval_rows),
        },
        "feature_names": list(FEATURE_NAMES),
        "feature_missingness": missingness,
        "target": {
            "name": "Y_6",
            "definition": "ln(max(sum(6 future 5m log-return^2), 1e-12)) same-session",
            "underlying_source": "option-Greek underlying_price observations (not OHLCV)",
            "horizon_steps": HORIZON_STEPS,
        },
        "evaluation": evaluation,
        "limitations": [
            "restricted exploratory pilot: 10 sessions, 4 evaluation sessions "
            "(<60-session gate)",
            "underlying prices are option-Greek underlying_price observations, "
            "not verified OHLCV bars",
            "provider publication/availability timestamps are not supplied; "
            "event timestamps treated as available",
            "first-order Greeks only; no second-order gamma endpoint; no stock/index entitlement",
            "no volume/OI full-chain completeness claim; OI matched on available contracts only",
            "no sealed holdout, no G0/G1/G2 claim, no tuning on evaluation sessions",
        ],
        "notes": [
            "all data local under ignored data/real_research_raw and raw records not embedded here",
            "B0/B1 calibrated on train residuals; B2 ridge point fit on train and "
            "residual quantiles on calibration session",
            "B2_full paired comparison baseline is B2_ridge_price_only; "
            "fewer days than the configured minimum => bootstrap inconclusive",
        ],
    }
    report["report_hash"] = canonical_json_sha256(report)
    out_dir = config.artifact_dir / "real_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "pilot_report.json"
    atomic_write_json(report_path, report, canonical=True)
    # Strip large raw hash map from returned summary? keep report full.
    return {**report, "report_path": str(report_path)}


__all__ = ["FEATURE_NAMES", "build_real_pilot_rows", "run_real_pilot"]
