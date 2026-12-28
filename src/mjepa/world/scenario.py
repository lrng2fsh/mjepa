"""Train-only out-of-fold residual library and seeded synthetic scenario paths (M09)."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..config import config_raw
from ..data.calendar import local_session_date
from ..data.ingest import canonical_store_for_config
from ..data.splits import load_split_samples, write_split_samples
from ..exceptions import ConfigError, RightsError
from ..features.dataset import _fold_feature_dir, _write_npz_deterministic
from ..profiles import frozen_feature_embedding, predict_states
from ..provenance import atomic_write_json, canonical_json_sha256, sha256_file
from ..types import LoadedConfig

WORLD_VERSION = "world-v1"
HORIZON_STEPS = 12
STEP_MINUTES = 5
IV_MIN = 0.01
IV_MAX = 3.0


def _world_dir(config: LoadedConfig, fold_id: str, *, synthetic: bool) -> Path:
    suffix = "synthetic" if synthetic else "real"
    return config.artifact_dir / f"{fold_id}_{suffix}_world"


def energy_score(samples: np.ndarray, observation: np.ndarray) -> float:
    """Energy score E||X-y|| - 0.5 E||X-X'|| for fixed sample matrix."""

    x = np.asarray(samples, dtype=np.float64)
    y = np.asarray(observation, dtype=np.float64).reshape(-1)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != y.shape[0] or x.shape[0] < 1:
        raise ConfigError("invalid energy score shapes")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ConfigError("non-finite energy score input")
    term1 = float(np.mean(np.linalg.norm(x - y[None, :], axis=1)))
    # E||X-X'|| over ordered pairs includes diagonal zeros.
    diff = x[:, None, :] - x[None, :, :]
    term2 = 0.5 * float(np.mean(np.linalg.norm(diff, axis=2)))
    return term1 - term2


def _session_path_blocks(
    config: LoadedConfig,
    *,
    fold_id: str,
    synthetic: bool,
    roles: Sequence[str],
) -> tuple[list[np.ndarray], list[int], dict[str, Any]]:
    """Construct 12-step residual blocks chronologically from train-role sessions."""

    store = canonical_store_for_config(
        config, provider="synthetic", synthetic=True, rights_scope_id="synthetic-local"
    )
    try:
        split_loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        split_manifest = dict(split_loaded["manifest"])
        samples = [dict(row) for row in split_loaded["samples"]]
    except ConfigError:
        result = write_split_samples(config, store, fold_id=fold_id, synthetic=synthetic)
        split_manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
        split_loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        samples = [dict(row) for row in split_loaded["samples"]]
    selected = [
        sample for sample in samples if str(sample.get("role")) in set(roles)
    ]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sample in selected:
        asset = str(sample["asset_id"])
        t = sample.get("t")
        session = local_session_date(t).isoformat() if isinstance(t, datetime) else ""
        if not session:
            continue
        grouped.setdefault((asset, session), []).append(sample)
    feature_root = _fold_feature_dir(config, fold_id, synthetic=synthetic) / "data"
    blocks: list[np.ndarray] = []
    regime_ids: list[int] = []
    state_model = None
    profile_state_path = (
        config.artifact_dir / f"{fold_id}_synthetic_profiles" / "state_model.npz"
    )
    if profile_state_path.is_file():
        with np.load(profile_state_path, allow_pickle=False) as archive:
            state_model = {
                "scaler_mean": np.asarray(archive["scaler_mean"]),
                "scaler_scale": np.asarray(archive["scaler_scale"]),
                "centers": np.asarray(archive["centers"]),
            }
    # Rolling train-only baseline mean from previously processed sessions.
    prior_returns: list[float] = []
    sessions_seen = 0
    for (asset, session), _group in sorted(grouped.items()):
        bars = store.read_table("underlying_bars", asset_id=asset, session_date=session)
        bars = sorted(
            [row for row in bars if isinstance(row.get("event_ts"), datetime)],
            key=lambda row: row["event_ts"],
        )
        feature_path = feature_root / asset / f"{session}.npz"
        if not bars or not feature_path.is_file():
            continue
        with np.load(feature_path, allow_pickle=False) as archive:
            decision_us = np.asarray(archive["decision_ts_us"], dtype=np.int64)
            norm_surface = np.asarray(archive["surface"], dtype=np.float64)
            norm_mask = np.asarray(archive["surface_mask"], dtype=bool)
            norm_context = np.asarray(archive["context"], dtype=np.float64)
            norm_context_mask = np.asarray(archive["context_mask"], dtype=bool)
        raw_surface_path = (
            config.data_dir
            / "features"
            / "raw"
            / "surface-v1"
            / asset
            / f"{session}.npz"
        )
        if raw_surface_path.is_file():
            with np.load(raw_surface_path, allow_pickle=False) as raw_archive:
                surface_values = np.asarray(
                    raw_archive["surface_values"], dtype=np.float64
                )
                surface_mask = np.asarray(raw_archive["surface_mask"], dtype=bool)
        else:
            surface_values = np.zeros((len(decision_us), 2, 16, 8, 16))
            surface_mask = np.zeros_like(surface_values, dtype=bool)
        session_embeddings = []
        for index in range(len(decision_us)):
            if index < len(norm_surface):
                session_embeddings.append(
                    frozen_feature_embedding(
                        norm_surface[index],
                        norm_mask[index],
                        norm_context[index],
                        norm_context_mask[index],
                    )
                )
            else:
                session_embeddings.append(np.zeros(128, dtype=np.float32))
        if state_model is not None and session_embeddings:
            session_states, _ = predict_states(
                np.vstack(session_embeddings), state_model
            )
        else:
            session_states = np.zeros(len(decision_us), dtype=np.int64)
        bar_by_us = {
            int(row["event_ts"].timestamp() * 1_000_000): row for row in bars
        }
        closes: list[float] = []
        ivs: list[float] = []
        spreads: list[float] = []
        for index in range(len(decision_us)):
            bar = bar_by_us.get(int(decision_us[index]))
            close = bar.get("close") if bar is not None else None
            if isinstance(close, (int, float)) and float(close) > 0:
                closes.append(float(close))
            else:
                closes.append(float("nan"))
            if index < len(surface_mask):
                mask = surface_mask[index]
            else:
                mask = np.zeros((2, 16, 8, 16), dtype=bool)
            if index < len(surface_values):
                vals = surface_values[index]
            else:
                vals = np.zeros((2, 16, 8, 16))
            iv_valid = vals[:, :, :, 2][mask[:, :, :, 2]]
            spread_valid = vals[:, :, :, 1][mask[:, :, :, 1]]
            iv = float(np.median(iv_valid)) if iv_valid.size else float("nan")
            ivs.append(iv if math.isfinite(iv) and iv > 0 else float("nan"))
            sp = float(np.median(spread_valid)) if spread_valid.size else float("nan")
            spreads.append(sp if math.isfinite(sp) and sp > 0 else float("nan"))
        returns = np.full(len(closes), np.nan, dtype=np.float64)
        for index in range(1, len(closes)):
            if (
                math.isfinite(closes[index])
                and math.isfinite(closes[index - 1])
                and closes[index - 1] > 0
            ):
                returns[index] = math.log(closes[index] / closes[index - 1])
        baseline = float(np.mean(prior_returns)) if prior_returns else 0.0
        for start in range(len(closes) - HORIZON_STEPS):
            end = start + HORIZON_STEPS
            window_returns = returns[start + 1 : end + 1]
            iv_window = np.asarray(ivs[start:end], dtype=np.float64)
            spread_window = np.asarray(spreads[start:end], dtype=np.float64)
            if (
                window_returns.shape[0] != HORIZON_STEPS
                or not np.all(np.isfinite(window_returns))
                or not np.all(np.isfinite(iv_window))
                or not np.all(np.isfinite(spread_window))
                or np.any(iv_window <= 0)
                or np.any(spread_window <= 0)
                or np.any(window_returns <= -0.9)
            ):
                continue
            log_iv_change = np.diff(np.log(iv_window), prepend=math.log(iv_window[0]))
            log_spread_change = np.diff(
                np.log(spread_window), prepend=math.log(spread_window[0])
            )
            residual = window_returns - baseline
            block = np.stack([residual, log_iv_change, log_spread_change], axis=1)
            blocks.append(block.astype(np.float64))
            regime = (
                int(session_states[start])
                if start < len(session_states)
                else 0
            )
            regime_ids.append(regime)
        prior_returns.extend(
            float(value)
            for value in returns[1:]
            if math.isfinite(value) and value > -0.9
        )
        sessions_seen += 1
    meta = {
        "split_sha256": split_manifest.get("split_sha256"),
        "sessions": sessions_seen,
        "baseline": "rolling prior-session mean return (out-of-fold chronological)",
    }
    return blocks, regime_ids, meta


def fit_world_residual_library(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data world library requires written rights confirmation")
    blocks, regimes, meta = _session_path_blocks(
        config, fold_id=fold_id, synthetic=synthetic, roles=("train",)
    )
    if not blocks:
        raise ConfigError("no valid training residual blocks for world library")
    library = np.stack(blocks, axis=0)
    regime_array = np.asarray(regimes, dtype=np.int64)
    if not np.all(np.isfinite(library)):
        raise ConfigError("non-finite residual library")
    out_dir = _world_dir(config, fold_id, synthetic=synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    library_path = out_dir / "residual_library.npz"
    digest = _write_npz_deterministic(
        library_path,
        {
            "residuals": library.astype(np.float32),
            "regime": regime_array,
        },
    )
    manifest = {
        "schema_version": "1.0",
        "world_version": WORLD_VERSION,
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "config_sha256": config.sha256,
        "split_sha256": meta["split_sha256"],
        "library_path": str(library_path),
        "library_sha256": digest,
        "block_count": int(library.shape[0]),
        "horizon_steps": HORIZON_STEPS,
        "step_minutes": STEP_MINUTES,
        "regime_counts": {
            str(regime): int(np.sum(regime_array == regime))
            for regime in sorted(set(regime_array.tolist()))
        },
        "fit_hash": canonical_json_sha256(
            {
                "version": WORLD_VERSION,
                "blocks": int(library.shape[0]),
                "library_sha256": digest,
                "split_sha256": meta["split_sha256"],
            }
        ),
        "baseline": meta["baseline"],
        "fallback_rule": (
            "use same-regime pool if >=100 blocks else pooled training library "
            "with warning"
        ),
        "notes": [
            "train-only chronological residual blocks; no in-sample fitted residuals",
            "synthetic/local only; scenario paths are simulated, not actual fills",
        ],
    }
    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest, canonical=True)
    return {
        **manifest,
        "status": "fitted",
        "manifest_path": str(manifest_path),
    }


def _load_library(
    config: LoadedConfig, fold_id: str, synthetic: bool
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    out_dir = _world_dir(config, fold_id, synthetic=synthetic)
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ConfigError(f"world residual library missing: {manifest_path}; run `world fit` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    library_path = out_dir / "residual_library.npz"
    if not library_path.is_file() or sha256_file(library_path) != manifest.get("library_sha256"):
        raise ConfigError("world residual library checksum mismatch")
    with np.load(library_path, allow_pickle=False) as archive:
        residuals = np.asarray(archive["residuals"], dtype=np.float64)
        regime = np.asarray(archive["regime"], dtype=np.int64)
    if residuals.ndim != 3 or residuals.shape[1:] != (HORIZON_STEPS, 3):
        raise ConfigError("invalid residual library shape")
    return manifest, residuals, regime


def generate_synthetic_paths(
    residuals: np.ndarray,
    *,
    base_spot: float,
    base_iv: float,
    base_spread: float,
    base_tte_years: float,
    paths: int = 1000,
    seed: int = 42,
    drift: float = 0.0,
) -> dict[str, Any]:
    if residuals.ndim != 3 or residuals.shape[1:] != (HORIZON_STEPS, 3):
        raise ConfigError("residuals must be [N,12,3]")
    if residuals.shape[0] < 1:
        raise ConfigError("empty residual library")
    if paths < 1 or base_spot <= 0.0 or base_iv <= 0.0 or base_spread <= 0.0:
        raise ConfigError("invalid scenario parameters")
    rng = np.random.default_rng(int(seed))
    chosen = rng.integers(0, residuals.shape[0], size=int(paths))
    blocks = residuals[chosen]
    returns = blocks[:, :, 0] + float(drift)
    log_iv_change = blocks[:, :, 1]
    log_spread_change = blocks[:, :, 2]
    spot_path = np.empty((int(paths), HORIZON_STEPS), dtype=np.float64)
    iv_path = np.empty_like(spot_path)
    spread_path = np.empty_like(spot_path)
    tte_path = np.empty_like(spot_path)
    clipped = np.zeros_like(spot_path, dtype=bool)
    spot = float(base_spot)
    for step in range(HORIZON_STEPS):
        spot = spot * np.exp(returns[:, step])
        spot_path[:, step] = spot
        iv = base_iv * np.exp(log_iv_change[:, step])
        clipped_iv = (iv < IV_MIN) | (iv > IV_MAX)
        iv_path[:, step] = np.clip(iv, IV_MIN, IV_MAX)
        spread = base_spread * np.exp(log_spread_change[:, step])
        spread_clipped = spread < 0.0001
        spread_path[:, step] = np.maximum(spread, 0.0001)
        clipped[:, step] = clipped_iv | spread_clipped | (~np.isfinite(spot))
        tte_path[:, step] = float(base_tte_years) - (step + 1) * STEP_MINUTES / (365.0 * 1440.0)
    valid = (
        np.all(np.isfinite(spot_path), axis=1)
        & np.all(np.isfinite(iv_path), axis=1)
        & np.all(np.isfinite(spread_path), axis=1)
        & np.all(tte_path > 0.0, axis=1)
        & np.all(spot_path > 0.0, axis=1)
    )
    clipped_fraction = float(np.mean(clipped))
    rejected_fraction = float(np.mean(~valid))
    arrays = {
        "spot": spot_path.astype(np.float64),
        "iv": iv_path.astype(np.float64),
        "spread": spread_path.astype(np.float64),
        "tte_years": tte_path.astype(np.float64),
        "valid": valid,
    }
    digest = hashlib.sha256(
        np.round(spot_path, 6).tobytes()
        + np.round(iv_path, 6).tobytes()
        + np.round(spread_path, 6).tobytes()
    ).hexdigest()
    return {
        "arrays": arrays,
        "paths": int(paths),
        "seed": int(seed),
        "clipped_fraction": clipped_fraction,
        "rejected_fraction": rejected_fraction,
        "valid_path_count": int(np.sum(valid)),
        "path_hash": digest,
        "usable": bool(rejected_fraction <= 0.05 and clipped_fraction <= 0.05),
        "simulated": True,
    }


def simulate_world(
    config: LoadedConfig,
    *,
    asset_id: str,
    paths: int = 1000,
    seed: int = 42,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data scenario simulation requires written rights confirmation")
    manifest, residuals, regime = _load_library(config, fold_id, synthetic)
    raw = config_raw(config)
    data_cfg = raw["data"]
    assert isinstance(data_cfg, Mapping)
    try:
        split_loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        samples = [dict(row) for row in split_loaded["samples"]]
    except ConfigError:
        store = canonical_store_for_config(
            config, provider="synthetic", synthetic=True, rights_scope_id="synthetic-local"
        )
        result = write_split_samples(config, store, fold_id=fold_id, synthetic=synthetic)
        split_loaded = load_split_samples(config, fold_id=fold_id, synthetic=synthetic)
        samples = [dict(row) for row in split_loaded["samples"]]
        del result
    candidates = [
        sample
        for sample in samples
        if str(sample["asset_id"]) == asset_id
        and str(sample.get("role")) == "evaluation"
        and isinstance(sample.get("t"), datetime)
    ]
    if not candidates:
        raise ConfigError(f"no evaluation observation for asset {asset_id}")
    query = max(candidates, key=lambda row: row["t"])
    t = query["t"].astimezone(UTC)
    session = local_session_date(t).isoformat()
    feature_path = (
        _fold_feature_dir(config, fold_id, synthetic=synthetic)
        / "data"
        / asset_id
        / f"{session}.npz"
    )
    if not feature_path.is_file():
        raise ConfigError(f"feature file missing for scenario query: {feature_path}")
    decision_us = int(t.timestamp() * 1_000_000)
    with np.load(feature_path, allow_pickle=False) as archive:
        decisions = np.asarray(archive["decision_ts_us"], dtype=np.int64)
        matches = np.flatnonzero(decisions == decision_us)
        if not matches.size:
            raise ConfigError("query timestamp missing in feature file")
        idx = int(matches[0])
        raw_surface_path = (
            config.data_dir / "features" / "raw" / "surface-v1" / asset_id / f"{session}.npz"
        )
        if raw_surface_path.is_file():
            with np.load(raw_surface_path, allow_pickle=False) as raw_archive:
                surface = np.asarray(raw_archive["surface_values"][idx], dtype=np.float64)
                surface_mask = np.asarray(raw_archive["surface_mask"][idx], dtype=bool)
        else:
            surface = np.zeros((2, 16, 8, 16))
            surface_mask = np.zeros((2, 16, 8, 16), dtype=bool)
    iv_values = surface[:, :, :, 2][surface_mask[:, :, :, 2]]
    spread_values = surface[:, :, :, 1][surface_mask[:, :, :, 1]]
    base_iv = float(np.median(iv_values)) if iv_values.size else 0.2
    base_spread = float(np.median(spread_values)) if spread_values.size else 0.05
    store = canonical_store_for_config(
        config, provider="synthetic", synthetic=True, rights_scope_id="synthetic-local"
    )
    bars = store.read_table("underlying_bars", asset_id=asset_id, session_date=session)
    closes = [
        float(row["close"])
        for row in bars
        if isinstance(row.get("event_ts"), datetime)
        and row["event_ts"] <= t
        and isinstance(row.get("close"), (int, float))
        and float(row["close"]) > 0
    ]
    if not closes:
        raise ConfigError("no underlying close as-of scenario query")
    base_spot = closes[-1]
    same_regime = residuals[regime == int(regime[0])] if regime.size else residuals
    if same_regime.shape[0] >= 100:
        pool = same_regime
        pool_reason = "same_regime_pool"
    else:
        pool = residuals
        pool_reason = "pooled_fallback_insufficient_regime"
    base_tte = min(
        max(
            (row["expiry_ts"] - t).total_seconds() / (365.0 * 86400.0)
            for row in store.read_table("instruments", asset_id=asset_id)
            if row.get("asset_class") == "option"
            and isinstance(row.get("expiry_ts"), datetime)
            and row["expiry_ts"] > t
        )
        if any(
            row.get("asset_class") == "option"
            and isinstance(row.get("expiry_ts"), datetime)
            and row["expiry_ts"] > t
            for row in store.read_table("instruments", asset_id=asset_id)
        )
        else 14.0 / 365.0,
        21.0 / 365.0,
    )
    generated = generate_synthetic_paths(
        pool,
        base_spot=base_spot,
        base_iv=base_iv,
        base_spread=base_spread,
        base_tte_years=base_tte,
        paths=int(paths),
        seed=int(seed),
    )
    out_dir = _world_dir(config, fold_id, synthetic=synthetic)
    out_dir.mkdir(parents=True, exist_ok=True)
    path_file = out_dir / f"paths_{asset_id}_{seed}.npz"
    digest = _write_npz_deterministic(
        path_file,
        {**generated["arrays"], "path_hash": np.asarray(generated["path_hash"])},
    )
    summary = {
        "schema_version": "1.0",
        "status": "ok" if generated["usable"] else "UNUSABLE_PATHS",
        "world_version": WORLD_VERSION,
        "fold": fold_id,
        "asset_id": asset_id,
        "as_of": t.isoformat(),
        "seed": int(seed),
        "paths": int(paths),
        "library_sha256": manifest["library_sha256"],
        "pool_reason": pool_reason,
        "pool_blocks": int(pool.shape[0]),
        "base_spot": base_spot,
        "base_iv": base_iv,
        "base_spread": base_spread,
        "base_tte_years": base_tte,
        "path_hash": generated["path_hash"],
        "npz_sha256": digest,
        "path_file": str(path_file),
        "clipped_fraction": generated["clipped_fraction"],
        "rejected_fraction": generated["rejected_fraction"],
        "valid_path_count": generated["valid_path_count"],
        "usable": generated["usable"],
        "simulated": True,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "quality_flags": ["simulated_paths", "synthetic_only", "not_fills"],
        "notes": [
            "scenario outputs are simulated, never actual quotes/fills",
            "same seed/library/observation reproduces immutable path hash",
            "no future observation used; TTE>0 and positive spot/IV/spread enforced",
        ],
    }
    manifest_path = out_dir / f"simulation_{asset_id}_{seed}.json"
    atomic_write_json(manifest_path, summary, canonical=True)
    return {
        **summary,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
    }


def evaluate_synthetic_world(
    config: LoadedConfig,
    *,
    fold_id: str = "D1",
    synthetic: bool = True,
) -> dict[str, Any]:
    if not synthetic:
        raise RightsError("real-data world evaluation requires rights and explicit approval")
    manifest, residuals, regime = _load_library(config, fold_id, synthetic)
    blocks, _regimes, _ = _session_path_blocks(
        config, fold_id=fold_id, synthetic=synthetic, roles=("validation",)
    )
    if not blocks:
        raise ConfigError("no validation residual blocks for world evaluation")
    y = np.stack(blocks, axis=0)
    max_queries = min(64, y.shape[0])
    y = y[:max_queries]
    samples = 128
    conditional_scores: list[float] = []
    unconditional_scores: list[float] = []
    rng = np.random.default_rng(42)
    for index in range(y.shape[0]):
        obs = y[index]
        if np.any(regime == int(regime[0])):
            cond_pool = residuals[regime == int(regime[0])]
        else:
            cond_pool = residuals
        if cond_pool.shape[0] < 100:
            cond_pool = residuals
        uncond_pool = residuals
        cond_choice = rng.integers(0, cond_pool.shape[0], size=samples)
        uncond_choice = rng.integers(0, uncond_pool.shape[0], size=samples)
        conditional_samples = cond_pool[cond_choice].reshape(samples, -1)
        unconditional_samples = uncond_pool[uncond_choice].reshape(samples, -1)
        conditional_scores.append(
            energy_score(conditional_samples, obs.reshape(-1))
        )
        unconditional_scores.append(
            energy_score(unconditional_samples, obs.reshape(-1))
        )
    cond_mean = float(np.mean(conditional_scores))
    uncond_mean = float(np.mean(unconditional_scores))
    improvement = (
        (uncond_mean - cond_mean) / uncond_mean if uncond_mean > 0.0 else 0.0
    )
    report = {
        "schema_version": "1.0",
        "status": "INCONCLUSIVE",
        "gate_status": "SYNTHETIC_DIAGNOSTIC_ONLY",
        "fold": fold_id,
        "synthetic": True,
        "rights_scope_id": "synthetic-local",
        "scientific_pass": False,
        "enabled_as_default": False,
        "world_version": WORLD_VERSION,
        "library_fit_hash": manifest.get("fit_hash"),
        "fixed_sample_budget": samples,
        "query_count": int(y.shape[0]),
        "energy_score_conditional": cond_mean,
        "energy_score_unconditional": uncond_mean,
        "relative_improvement": float(improvement),
        "score_improved": bool(cond_mean < uncond_mean),
        "bootstrap_ci_pass": False,
        "rejection_policy": (
            "default reject if invalid/clipped fraction >5%; default gate requires "
            "new held-out paired CI >0"
        ),
        "notes": [
            "fixed sample budget energy-score diagnostic on synthetic validation blocks",
            "no new independent holdout/CI; default path generator remains disabled",
            "scenario P&L is never out-of-sample trade evidence",
        ],
    }
    out_dir = _world_dir(config, fold_id, synthetic=synthetic)
    report_path = out_dir / "evaluation.json"
    atomic_write_json(report_path, report, canonical=True)
    return {
        **report,
        "report_path": str(report_path),
        "report_sha256": canonical_json_sha256(report),
    }


__all__ = [
    "HORIZON_STEPS",
    "WORLD_VERSION",
    "energy_score",
    "evaluate_synthetic_world",
    "fit_world_residual_library",
    "generate_synthetic_paths",
    "simulate_world",
]
