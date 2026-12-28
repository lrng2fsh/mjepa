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
