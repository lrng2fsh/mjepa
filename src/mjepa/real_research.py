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
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import config_raw
from .data.calendar import trading_sessions
from .evaluation.bootstrap import holm_correction, paired_block_bootstrap
from .evaluation.metrics import aggregate_daily_asset_equal, interval_coverage, interval_width
from .exceptions import ConfigError, GateError
from .provenance import atomic_write_json, canonical_json_sha256, sha256_file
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
IV_FEATURES = ("iv_median", "iv_atm", "iv_change_6")
QUOTE_FEATURES = (
    "spread_rel_median",
    "quote_valid_frac",
    "log_oi_sum",
    "n_contracts",
)
GREEK_FEATURES = ("delta_abs_median", "theta_abs_median", "vega_median")
NO_GREEK_FEATURES = PRICE_ONLY_FEATURES + IV_FEATURES + QUOTE_FEATURES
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
    greeks: pd.DataFrame, oi: pd.DataFrame, session: str
) -> dict[pd.Timestamp, dict[str, float]]:
    key = ["symbol", "expiration", "strike", "right", "timestamp"]
    frame = greeks.copy()
    expiry = pd.to_datetime(frame["expiration"], errors="coerce")
    dte = (expiry - pd.Timestamp(session)).dt.days
    frame = frame[(dte >= 0) & (dte <= 21)]
    merged = frame.drop_duplicates(key)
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
    greeks, oi = _load_session_frames(raw_root, asset, session)
    underlying = _underlying_series(greeks)
    timestamps = list(underlying.index)
    prices = underlying.to_numpy(dtype=np.float64)
    log_returns = np.diff(np.log(prices))
    option_features = _option_features_by_timestamp(greeks, oi, session)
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
    fold: Mapping[str, Any], sessions: Sequence[str]
) -> dict[str, list[str]]:
    roles = ("train", "validation", "calibration", "evaluation")
    out: dict[str, list[str]] = {}
    for role in roles:
        bounds = fold[role]
        out[role] = [session for session in sessions if _in_range(session, bounds)]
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
) -> dict[str, Any]:
    raw = config_raw(config)
    eval_cfg = raw["evaluation"]
    assert isinstance(eval_cfg, Mapping)
    role_sessions = _sessions_for_fold(fold, sessions)
    train_rows = _select_rows(all_rows, role_sessions["train"])
    cal_rows = _select_rows(all_rows, role_sessions["calibration"])
    eval_rows = _select_rows(all_rows, role_sessions["evaluation"])
    if not train_rows or not cal_rows or not eval_rows:
        raise ConfigError(
            f"fold {fold_id} missing rows: train={len(train_rows)} "
            f"calibration={len(cal_rows)} evaluation={len(eval_rows)}"
        )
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
    price_medians = full_medians[: len(PRICE_ONLY_FEATURES)]
    no_greek_idx = [FEATURE_NAMES.index(name) for name in NO_GREEK_FEATURES]
    no_greek_medians = full_medians[no_greek_idx]
    b2_price_pred, _ = _fit_residual_ridge(
        train_rows, cal_rows, eval_rows, PRICE_ONLY_FEATURES, price_medians
    )
    b2_no_greek_pred, _ = _fit_residual_ridge(
        train_rows, cal_rows, eval_rows, NO_GREEK_FEATURES, no_greek_medians
    )
    b2_full_pred, _ = _fit_residual_ridge(
        train_rows, cal_rows, eval_rows, FEATURE_NAMES, full_medians
    )
    evaluation: dict[str, Any] = {
        "B0_unconditional": _evaluate_model("B0_unconditional", eval_rows, b0_pred),
        "B1_persistence": _evaluate_model("B1_persistence", eval_rows, b1_pred),
        "B2_ridge_price_only": _evaluate_model(
            "B2_ridge_price_only", eval_rows, b2_price_pred
        ),
        "B2_ridge_no_greek": _evaluate_model(
            "B2_ridge_no_greek", eval_rows, b2_no_greek_pred
        ),
        "B2_ridge_full": _evaluate_model("B2_ridge_full", eval_rows, b2_full_pred),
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
        "B2_ridge_price_only_vs_B1_persistence": (
            "B1_persistence",
            "B2_ridge_price_only",
        ),
    }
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
    holm = holm_correction(p_values) if p_values else {}
    eval_days = max(int(item["day_count"]) for item in evaluation.values())
    min_days = int(eval_cfg["min_eval_sessions"])
    sufficient = eval_days >= min_days
    min_rel = float(eval_cfg.get("primary_min_rel_improvement", 0.02))

    def _gate_fields(key: str) -> dict[str, Any]:
        comp = comparisons[key]
        rel = comp.get("mean_relative_improvement")
        lower = bool(comp.get("ci95_lower_positive", False))
        return {
            "comparison": key,
            "relative_improvement": rel,
            "ci95_lower": comp.get("ci_low"),
            "ci95_upper": comp.get("ci_high"),
            "ci95_lower_positive": lower,
            "p_value_one_sided": comp.get("p_value_one_sided"),
            "meets_min_improvement": bool(
                sufficient
                and rel is not None
                and float(rel) >= min_rel
                and lower
                and not bool(comp.get("inconclusive", True))
            ),
        }

    h1 = _gate_fields("B2_ridge_no_greek_vs_B2_ridge_price_only")
    h2 = _gate_fields("B2_ridge_full_vs_B2_ridge_no_greek")
    combined = _gate_fields("B2_ridge_full_vs_B2_ridge_price_only")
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
        "assets": sorted({str(row["asset_id"]) for row in eval_rows}),
        "sessions": {
            role: list(role_sessions[role])
            for role in ("train", "calibration", "evaluation")
        },
        "validation_session_count": len(role_sessions["validation"]),
        "row_counts": {
            "train": len(train_rows),
            "calibration": len(cal_rows),
            "evaluation": len(eval_rows),
        },
        "evaluation_day_count": eval_days,
        "min_eval_sessions": min_days,
        "sufficient_sample": sufficient,
        "feature_names": list(FEATURE_NAMES),
        "no_greek_feature_names": list(NO_GREEK_FEATURES),
        "feature_missingness": missingness,
        "target": {
            "name": "Y_6",
            "definition": "ln(max(sum(6 future 5m log-return^2), 1e-12)) same-session",
            "underlying_source": "option-Greek underlying_price observations (not OHLCV)",
            "horizon_steps": HORIZON_STEPS,
        },
        "evaluation": evaluation,
        "comparisons": comparisons,
        "multiple_comparisons": holm,
        "primary_min_rel_improvement": min_rel,
        "h1_quotes_iv_increment": h1,
        "h2_greek_increment": h2,
        "full_vs_price_only": combined,
        "limitations": [
            "restricted study on option-Greek underlying_price observations, "
            "not verified OHLCV bars",
            "provider publication/availability timestamps are not supplied; "
            "event timestamps treated as available",
            "first-order Greeks only with strike_range=2 (4 near-ATM strikes per "
            "expiration); second-order Greeks require PROFESSIONAL subscription",
            "stock intraday endpoints denied under FREE stock subscription; "
            "quote fields use Greek-endpoint bid/ask (verified equal on overlap)",
            "no volume/OI full-chain completeness claim; OI matched on available contracts only",
            "no sealed holdout F access, no G0/G1/G2 claim, no tuning on evaluation sessions",
        ],
        "notes": [
            "all data local under ignored data/real_research_raw; raw records not embedded",
            "B0/B1 residual quantiles from train; B2 ridge point fit on train and "
            "residual quantiles from calibration sessions",
            "paired block bootstrap uses configured block length, resamples, seed "
            "and min_eval_sessions",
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
    folds: Sequence[str] | str = "D1,D2,D3",
    assets: tuple[str, ...] = ("SPY", "QQQ", "NVDA"),
) -> dict[str, Any]:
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
        for role in ("train", "calibration", "evaluation"):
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
    all_rows: list[dict[str, Any]] = []
    for session in sessions:
        for asset in assets:
            all_rows.extend(build_real_pilot_rows(root, asset, session))
    if not all_rows:
        raise ConfigError("no real research rows constructed")

    fold_reports: dict[str, Any] = {}
    for fold_id in fold_ids:
        fold_reports[fold_id] = _evaluate_fold(
            config, fold_id, specs[fold_id], all_rows, sessions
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
        if bool(item.get("h1_quotes_iv_increment", {}).get("meets_min_improvement"))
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
                "h1_quotes_iv_increment": report["h1_quotes_iv_increment"],
                "h2_greek_increment": report["h2_greek_increment"],
                "full_vs_price_only": report["full_vs_price_only"],
                "report_path": report["report_path"],
                "report_hash": report["report_hash"],
            }
            for fold_id, report in fold_reports.items()
        },
        "fold_reports": fold_reports,
        "all_folds_sufficient": all_sufficient,
        "positive_dev_folds": positive_folds,
        "min_positive_dev_folds": min_positive,
        "dev_gate_met": dev_gate_met,
        "limitations": [
            "restricted study on option-Greek underlying_price observations, "
            "not verified OHLCV bars",
            "provider publication/availability timestamps are not supplied; "
            "event timestamps treated as available",
            "first-order Greeks only with strike_range=2 (4 near-ATM strikes per "
            "expiration); second-order Greeks require PROFESSIONAL subscription",
            "stock intraday endpoints denied under FREE stock subscription; "
            "quote fields use Greek-endpoint bid/ask (verified equal on overlap)",
            "no G0/G1/G2 claim; scientific_pass remains false pending independent review",
            "sealed holdout F not accessed",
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
