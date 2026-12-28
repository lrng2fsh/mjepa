"""Offline command line interface for MJEPA M00."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import load_config
from .doctor import collect_doctor_report
from .exceptions import ConfigError, MjepaError, exit_code_for_exception
from .provenance import atomic_write_json
from .providers import (
    ROUTE_SPECS,
    ProviderRightsError,
    RightsPolicy,
    create_provider,
    summarize_raw_batch,
)
from .synthetic import generate_synthetic_fixture
from .types import SyntheticMode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mjepa",
        description="MJEPA offline research toolkit (M00 bootstrap commands only)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="report offline environment diagnostics")
    doctor.add_argument("--config", required=True, help="path to validated config JSON")

    config_parser = subparsers.add_parser("config", help="configuration commands")
    config_sub = config_parser.add_subparsers(dest="config_command", required=True)
    validate = config_sub.add_parser("validate", help="strictly validate configuration")
    validate.add_argument("--config", required=True, help="path to validated config JSON")

    synthetic = subparsers.add_parser("synthetic", help="synthetic fixture commands")
    synthetic_sub = synthetic.add_subparsers(dest="synthetic_command", required=True)
    generate = synthetic_sub.add_parser(
        "generate", help="generate deterministic SYN_A/B/C fixture data"
    )
    generate.add_argument("--config", required=True, help="path to validated config JSON")
    generate.add_argument("--sessions", type=int, default=3, help="number of sessions (1..60)")
    generate.add_argument("--seed", type=int, default=42, help="NumPy RNG seed")
    generate.add_argument(
        "--mode", choices=("signal", "null"), default="signal", help="generator mode"
    )

    providers = subparsers.add_parser("providers", help="provider capabilities and probe")
    providers_sub = providers.add_subparsers(dest="providers_command", required=True)
    capabilities = providers_sub.add_parser(
        "capabilities", help="report provider capability/rights status"
    )
    capabilities.add_argument("--config", required=True, help="path to validated config JSON")
    capabilities.add_argument(
        "--provider", default="synthetic", choices=("synthetic", "theta_v3")
    )
    capabilities.add_argument("--rights", default=None, help="optional rights manifest path")

    probe = providers_sub.add_parser("probe", help="plan or execute a bounded provider probe")
    probe.add_argument("--config", required=True, help="path to validated config JSON")
    probe.add_argument("--provider", default="synthetic", choices=("synthetic", "theta_v3"))
    probe.add_argument("--rights", default=None, help="optional rights manifest path")
    probe.add_argument("--capability", default="option_quote_history")
    probe.add_argument("--asset", default=None)
    probe.add_argument("--date", default=None)
    probe.add_argument("--expiration", default=None)
    probe.add_argument("--interval", default=None)
    probe.add_argument("--approval-ref", default=None)
    probe_mode = probe.add_mutually_exclusive_group()
    probe_mode.add_argument("--dry-run", action="store_true")
    probe_mode.add_argument("--execute", action="store_true")
    return parser


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    report = collect_doctor_report(config)
    _emit_json(report)
    return 0


def _cmd_config_validate(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    _emit_json(
        {
            "status": "valid",
            "config": str(config.path),
            "root": str(config.root),
            "spec_version": config.raw["spec_version"],
            "mode": config.raw["mode"],
            "sha256": config.sha256,
            "data_dir": str(config.data_dir),
            "artifact_dir": str(config.artifact_dir),
            "synthetic": True,
            "external_permissions": {
                "real_data": False,
                "cloud": False,
                "external_decisions": False,
            },
        }
    )
    return 0


def _cmd_synthetic_generate(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    mode: SyntheticMode = args.mode
    result = generate_synthetic_fixture(
        config,
        sessions=args.sessions,
        seed=args.seed,
        mode=mode,
    )
    _emit_json(
        {
            "status": "generated",
            "output_dir": str(result.output_dir),
            "manifest_path": str(result.manifest_path),
            "manifest_sha256": result.manifest_sha256,
            "content_sha256": result.content_sha256,
            "file_hashes": result.file_hashes,
            "row_counts": result.row_counts,
            "sessions": result.sessions,
            "seed": result.seed,
            "mode": result.mode,
            "synthetic": True,
        }
    )
    return 0


def _load_cli_rights(config_path: str, rights_path: str | None) -> RightsPolicy:
    if rights_path is not None:
        return RightsPolicy.from_file(rights_path)
    default_path = Path(config_path).resolve().parent.parent / "configs" / "data_rights.json"
    if default_path.is_file():
        return RightsPolicy.from_file(default_path)
    return RightsPolicy()


def _cmd_providers_capabilities(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    rights = _load_cli_rights(args.config, args.rights)
    provider = create_provider(args.provider, config=config, rights=rights)
    report = provider.capabilities()
    payload = report.to_dict()
    payload["status"] = "ok"
    _emit_json(payload)
    return 0


def _default_probe_asset(config: dict[str, Any], provider_name: str) -> str:
    if provider_name == "synthetic":
        return "SYN_A"
    data = config.get("data")
    if isinstance(data, dict):
        pilot = data.get("pilot_universe_proposed")
        if isinstance(pilot, list) and pilot and isinstance(pilot[0], str):
            return pilot[0]
    return "SYN_A"


def _cmd_providers_probe(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    rights = _load_cli_rights(args.config, args.rights)
    provider = create_provider(args.provider, config=config, rights=rights)
    capability = str(args.capability)
    if capability not in ROUTE_SPECS:
        raise ConfigError(f"unsupported provider capability: {capability}")
    spec = ROUTE_SPECS[capability]
    execute = bool(args.execute) and not bool(args.dry_run)
    asset = args.asset or _default_probe_asset(config.raw, provider.name)
    from datetime import date as date_cls
    from datetime import timedelta

    raw_date = args.date or "2024-01-02"
    try:
        parsed_date = date_cls.fromisoformat(
            f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
            if len(raw_date) == 8 and raw_date.isdigit()
            else raw_date
        )
    except ValueError as exc:
        raise ConfigError(f"invalid probe date: {raw_date!r}") from exc
    raw_expiration = args.expiration or (parsed_date + timedelta(days=3)).isoformat()
    plan = provider.plan(
        capability,
        asset=asset,
        date=raw_date if spec.allows_date else None,
        expiration=raw_expiration if spec.allows_expiration else None,
        interval=(args.interval or "5m") if "interval" in spec.allowed_params else None,
        dry_run=not execute,
    )
    report = provider.capabilities()
    if not execute:
        _emit_json(
            {
                "status": "planned",
                "dry_run": True,
                "provider": provider.name,
                "synthetic": provider.synthetic,
                "rights_status": report.rights_status,
                "blocked_reason": report.blocked_reason,
                "plans": [plan.to_dict()],
            }
        )
        return 0
    if not args.approval_ref or not str(args.approval_ref).strip():
        raise ProviderRightsError("--execute requires explicit --approval-ref")
    if provider.synthetic:
        batch = provider.fetch(plan)
    else:
        batch = provider.fetch(
            plan,
            approval_reference=str(args.approval_ref),
        )
    summary = summarize_raw_batch(batch)
    persist = provider.synthetic or rights.allows("storage", provider=provider.name)
    persisted = False
    manifest_path: Path | None = None
    if persist:
        probes_dir = config.artifact_dir / "probes"
        manifest_path = probes_dir / f"{plan.request_hash[:16]}.json"
        atomic_write_json(manifest_path, summary, canonical=False)
        persisted = True
    manifest_payload: dict[str, Any] = {
        "status": "executed",
        "dry_run": False,
        "provider": provider.name,
        "synthetic": provider.synthetic,
        "plan": plan.to_dict(),
        "summary": summary,
        "manifest": summary,
        "sanitized": True,
        "persisted": persisted,
    }
    if manifest_path is not None and persisted:
        manifest_payload["manifest_path"] = str(manifest_path)
    _emit_json(manifest_payload)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning documented process exit codes."""

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "config" and args.config_command == "validate":
            return _cmd_config_validate(args)
        if args.command == "synthetic" and args.synthetic_command == "generate":
            return _cmd_synthetic_generate(args)
        if args.command == "providers" and args.providers_command == "capabilities":
            return _cmd_providers_capabilities(args)
        if args.command == "providers" and args.providers_command == "probe":
            return _cmd_providers_probe(args)
        raise ConfigError(f"unsupported command: {args.command}")
    except MjepaError as exc:
        print(f"error [{exc.error_name}]: {exc}", file=sys.stderr)
        return exit_code_for_exception(exc)
    except KeyboardInterrupt:  # pragma: no cover - interactive interruption
        print("interrupted", file=sys.stderr)
        return 4
    except Exception as exc:  # defensive: never leak secret-rich tracebacks
        print(f"error [runtime_error]: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
