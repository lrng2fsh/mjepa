"""Dry-run bounded expansion proposals for M15 (no automatic scale/download)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..config import config_raw
from ..exceptions import ConfigError, GateError
from ..provenance import canonical_json_sha256
from ..types import LoadedConfig

SUPPORTED_EXPANSIONS = (
    "minute_data",
    "more_assets",
    "higher_greeks",
    "zero_dte",
    "fundamentals_events_macro",
    "futures_crypto",
    "full_iv_surface",
    "larger_patch_encoder",
    "discrete_vq_vae",
)


def propose_expansion(
    config: LoadedConfig,
    *,
    hypothesis: str = "expansion",
    dry_run: bool = True,
) -> dict[str, Any]:
    if str(hypothesis).strip().lower() != "expansion":
        raise ConfigError(f"unsupported M15 hypothesis: {hypothesis}")
    if not dry_run:
        raise GateError(
            "expansion proposal execution requires positive untouched G2/G4 evidence, "
            "M12 registry authorization, explicit budget/license and operator approval"
        )
    raw = config_raw(config)
    limits = raw["limits"]
    optional = raw["optional"]
    assert isinstance(limits, Mapping)
    assert isinstance(optional, Mapping)
    proposal = {
        "schema_version": "1.0",
        "proposal_type": "EXPANSION_DRY_RUN",
        "hypothesis": "expansion",
        "supported_options": list(SUPPORTED_EXPANSIONS),
        "selection_rule": "choose one expansion at a time with its own ADR/pilot/new sealed window",
        "current_config_sha256": config.sha256,
        "current_mode": str(raw["mode"]),
        "requirements_before_any_scale": {
            "positive_g2_on_untouched_evaluation": False,
            "positive_g4_economic_on_untouched_evaluation": False,
            "m12_registry_registration_required": True,
            "explicit_budget_and_license_required": True,
            "new_scope_rights_and_instrument_conventions_verified": False,
            "new_independent_sealed_window_required": True,
        },
        "new_scope_checks_required": {
            "minute_data": [
                "vendor rights for minute history",
                "storage/load pilot",
                "latency semantics",
            ],
            "zero_dte": [
                "exact expiry/settlement",
                "provider min-TTE convention",
                "singularity tests",
                "AM/PM settlement",
            ],
            "futures_crypto": [
                "contract roll/multiplier",
                "24h calendar/cost/venue",
                "funding",
            ],
            "fundamentals_events_macro": [
                "vintage/as-of timestamps",
                "known earnings availability",
                "no survivor bias",
            ],
            "default": [
                "rights/entitlements",
                "point-in-time availability",
                "cost estimate",
                "fresh held-out window",
            ],
        },
        "budget": {
            "approved_spend_usd": float(limits.get("approved_spend_usd", 0)),
            "allow_real_data": bool(limits.get("allow_real_data", False)),
            "allow_cloud": bool(limits.get("allow_cloud", False)),
            "external_calls": False,
            "max_disk_gb_decimal": float(limits.get("max_disk_gb_decimal", 50)),
        },
        "execution_authorized": False,
        "download_authorized": False,
        "scientific_pass": False,
        "notes": [
            "dry-run only; no data download, compute expansion, provider call or model launch",
            "G2/G4 evidence on untouched evaluations is absent; M15 is deferred",
            "proposal must become ADR plus preregistered single-scope pilot before execution",
        ],
    }
    digest = canonical_json_sha256(proposal)
    return {
        "status": "DRY_RUN_ONLY",
        "dry_run": True,
        "execution_authorized": False,
        "scientific_pass": False,
        "real_data_blocked": False,
        "proposal_hash": digest,
        "proposal": proposal,
        "pytest_guidance": "existing full test suite; no expansion execution path enabled",
    }


__all__ = ["SUPPORTED_EXPANSIONS", "propose_expansion"]
