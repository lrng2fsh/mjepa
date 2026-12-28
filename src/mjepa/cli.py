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
    generate.add_argument("--sessions", type=int, default=3, help="number of sessions (1..160)")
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

    data_parser = subparsers.add_parser("data", help="canonical data pipeline")
    data_sub = data_parser.add_subparsers(dest="data_command", required=True)
    ingest = data_sub.add_parser("ingest", help="ingest raw fixture into canonical Parquet")
    ingest.add_argument("--config", required=True)
    ingest.add_argument("--provider", default="synthetic")
    ingest.add_argument("--dry-run", action="store_true")
    audit = data_sub.add_parser("audit", help="DuckDB SQL audit and snapshot coverage")
    audit.add_argument("--config", required=True)
    audit.add_argument("--provider", default="synthetic")

    splits = subparsers.add_parser("splits", help="chronological split manifests")
    splits_sub = splits.add_subparsers(dest="splits_command", required=True)
    build = splits_sub.add_parser("build", help="build purged/embargoed sample manifest")
    build.add_argument("--config", required=True)
    build.add_argument("--fold", default="D1")
    build.add_argument("--synthetic", action="store_true")

    features = subparsers.add_parser("features", help="surface/context feature commands")
    features_sub = features.add_subparsers(dest="features_command", required=True)
    fbuild = features_sub.add_parser("build", help="build masked surface/context tensors")
    fbuild.add_argument("--config", required=True)
    fbuild.add_argument("--fold", default="D1")
    fbuild.add_argument("--synthetic", action="store_true")
    faudit = features_sub.add_parser("audit", help="audit feature manifest and quality")
    faudit.add_argument("--config", required=True)
    faudit.add_argument("--fold", default="D1")
    faudit.add_argument("--synthetic", action="store_true")

    labels = subparsers.add_parser("labels", help="forward label tables")
    labels_sub = labels.add_subparsers(dest="labels_command", required=True)
    lbuild = labels_sub.add_parser("build", help="build separate label table")
    lbuild.add_argument("--config", required=True)
    lbuild.add_argument("--fold", default="D1")
    lbuild.add_argument("--synthetic", action="store_true")

    train = subparsers.add_parser("train", help="baseline/model training")
    train_sub = train.add_subparsers(dest="train_command", required=True)
    baseline = train_sub.add_parser("baseline", help="fit deterministic B0/B1/B2 baselines")
    baseline.add_argument("--config", required=True)
    baseline.add_argument("--fold", default="D1")
    baseline.add_argument("--synthetic", action="store_true")
    baseline.add_argument("--model", default="all")
    for name, help_text in (
        ("jepa", "train MJEPA V1 online/target model"),
        ("supervised", "train same-capacity supervised B3 baseline"),
    ):
        sub = train_sub.add_parser(name, help=help_text)
        sub.add_argument("--config", required=True)
        sub.add_argument("--fold", default="D1")
        sub.add_argument("--synthetic", action="store_true")
        sub.add_argument("--steps", type=int, default=200)
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--seed", type=int, default=None)
        sub.add_argument("--resume", action="store_true")
        sub.add_argument("--stop-after", type=int, default=None)

    model = subparsers.add_parser("model", help="model collapse and control audit")
    model_sub = model.add_subparsers(dest="model_command", required=True)
    maudit = model_sub.add_parser("audit", help="audit trained JEPA checkpoint")
    maudit.add_argument("--config", required=True)
    maudit.add_argument("--fold", default="D1")
    maudit.add_argument("--synthetic", action="store_true")
    maudit.add_argument("--device", default="cpu")

    research = subparsers.add_parser("research", help="preregistration and walk-forward reports")
    research_sub = research.add_subparsers(dest="research_command", required=True)
    prereg = research_sub.add_parser("preregister", help="validate preregistration draft")
    prereg.add_argument("--config", required=True)
    prereg.add_argument("--hypothesis", default="H1-H3")
    prereg.add_argument("--dry-run", action="store_true")
    wf = research_sub.add_parser(
        "walkforward", help="synthetic rehearsal / rights-gated walk-forward"
    )
    wf.add_argument("--config", required=True)
    wf.add_argument(
        "--folds",
        default=None,
        help="comma-separated fold ids; default all configured non-sealed folds",
    )
    wf.add_argument("--synthetic", action="store_true")
    report = research_sub.add_parser("report", help="development or final report")
    report.add_argument("--config", required=True)
    report.add_argument("--stage", choices=("development", "final"), default="development")
    rqueue = research_sub.add_parser("queue", help="plan-only research hypothesis queue")
    rqueue.add_argument("--config", required=True)
    rqueue.add_argument("--dry-run", action="store_true")
    rpropose = research_sub.add_parser("propose", help="dry-run expansion proposal")
    rpropose.add_argument("--config", required=True)
    rpropose.add_argument("--hypothesis", default="expansion")
    rpropose.add_argument("--dry-run", action="store_true")
    rreal = research_sub.add_parser(
        "real-pilot", help="restricted local real-data fold evaluation"
    )
    rreal.add_argument("--config", required=True)
    rreal.add_argument("--raw-root", default="data/real_research_raw")
    rreal.add_argument(
        "--folds",
        default=None,
        help="comma-separated fold ids; default all configured non-sealed folds",
    )
    rjepa = research_sub.add_parser(
        "jepa-test",
        help="pre-registered restricted JEPA vs matched supervised B3 test",
    )
    rjepa.add_argument("--config", required=True)
    rjepa.add_argument("--raw-root", default="data/real_research_raw")
    rjepa.add_argument("--fold", default="E6")
    rjepa.add_argument("--seeds", default="42,43,44")
    rjepa.add_argument("--pretrain-epochs", type=int, default=5)
    rjepa.add_argument("--supervised-epochs", type=int, default=10)
    rjepa.add_argument("--finetune-epochs", type=int, default=5)
    rjepa.add_argument("--learning-rate", type=float, default=3e-4)

    world = subparsers.add_parser("world", help="synthetic residual scenario library")
    world_sub = world.add_subparsers(dest="world_command", required=True)
    wfit = world_sub.add_parser("fit", help="fit train-only out-of-fold residual library")
    wfit.add_argument("--config", required=True)
    wfit.add_argument("--fold", default="D1")
    wfit.add_argument("--synthetic", action="store_true")
    wsim = world_sub.add_parser("simulate", help="seeded simulated scenario paths")
    wsim.add_argument("--config", required=True)
    wsim.add_argument("--asset", required=True)
    wsim.add_argument("--paths", type=int, default=1000)
    wsim.add_argument("--seed", type=int, default=42)
    wsim.add_argument("--fold", default="D1")
    wsim.add_argument("--synthetic", action="store_true")
    weval = world_sub.add_parser("evaluate", help="synthetic energy-score diagnostic")
    weval.add_argument("--config", required=True)
    weval.add_argument("--fold", default="D1")
    weval.add_argument("--synthetic", action="store_true")

    profiles = subparsers.add_parser("profiles", help="asset profiles and train-only states")
    profiles_sub = profiles.add_subparsers(dest="profiles_command", required=True)
    pfit = profiles_sub.add_parser("fit", help="fit asset vocabulary and state profiles")
    pfit.add_argument("--config", required=True)
    pfit.add_argument("--fold", default="D1")
    pfit.add_argument("--synthetic", action="store_true")

    memory = subparsers.add_parser("memory", help="historical neighbor memory")
    memory_sub = memory.add_subparsers(dest="memory_command", required=True)
    mbuild = memory_sub.add_parser("build", help="build train-only memory index")
    mbuild.add_argument("--config", required=True)
    mbuild.add_argument("--fold", default="D1")
    mbuild.add_argument("--synthetic", action="store_true")
    mquery = memory_sub.add_parser("query", help="as-of historical neighbor query")
    mquery.add_argument("--config", required=True)
    mquery.add_argument("--asset", required=True)
    mquery.add_argument("--as-of", required=True)
    mquery.add_argument("--fold", default="D1")
    mquery.add_argument("--k", type=int, default=20)
    mquery.add_argument("--synthetic", action="store_true")

    shadow = subparsers.add_parser("shadow", help="mock/paper shadow replay and status")
    shadow_sub = shadow.add_subparsers(dest="shadow_command", required=True)
    sreplay = shadow_sub.add_parser("replay", help="idempotent synthetic mock replay")
    sreplay.add_argument("--config", required=True)
    sreplay.add_argument("--synthetic", action="store_true")
    sstatus = shadow_sub.add_parser("status", help="shadow process/status summary")
    sstatus.add_argument("--config", required=True)

    economic = subparsers.add_parser("economic", help="synthetic-only economic replay/report")
    economic_sub = economic.add_subparsers(dest="economic_command", required=True)
    ereplay = economic_sub.add_parser("replay", help="replay synthetic straddle fills/ledger")
    ereplay.add_argument("--config", required=True)
    ereplay.add_argument("--fold", default="D1")
    ereplay.add_argument("--synthetic", action="store_true")
    ereport = economic_sub.add_parser("report", help="paired synthetic economic report")
    ereport.add_argument("--config", required=True)
    ereport.add_argument("--fold", default="D1")
    ereport.add_argument("--synthetic", action="store_true")

    decision = subparsers.add_parser("decision", help="optional local/mock decision adapter")
    decision_sub = decision.add_subparsers(dest="decision_command", required=True)
    dcheck = decision_sub.add_parser("check", help="validate decision policy/contract")
    dcheck.add_argument("--config", required=True)
    dcheck.add_argument("--provider", choices=("local", "jev"), default="local")
    dcheck.add_argument("--mock", action="store_true")
    dcheck.add_argument("--synthetic", action="store_true")

    api_parser = subparsers.add_parser("api", help="read-only localhost API checks")
    api_sub = api_parser.add_subparsers(dest="api_command", required=True)
    apicheck = api_sub.add_parser("check", help="validate API routes/contracts locally")
    apicheck.add_argument("--config", required=True)
    apicheck.add_argument("--synthetic", action="store_true")

    studio = subparsers.add_parser("studio", help="offline research report")
    studio_sub = studio.add_subparsers(dest="studio_command", required=True)
    sreport = studio_sub.add_parser("report", help="generate truthful offline report")
    sreport.add_argument("--config", required=True)
    sreport.add_argument("--synthetic", action="store_true")

    registry = subparsers.add_parser("registry", help="local research registry")
    registry_sub = registry.add_subparsers(dest="registry_command", required=True)
    rinit = registry_sub.add_parser("init", help="initialize/migrate registry database")
    rinit.add_argument("--config", required=True)
    rlist = registry_sub.add_parser("list", help="list runs, hypotheses and pointers")
    rlist.add_argument("--config", required=True)

    evaluate = subparsers.add_parser("evaluate", help="offline baseline evaluation")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--fold", default="D1")
    evaluate.add_argument("--synthetic", action="store_true")

    tokenize = subparsers.add_parser("tokenize", help="patch tokenizer fitting/audit")
    tokenize_sub = tokenize.add_subparsers(dest="tokenize_command", required=True)
    tfit = tokenize_sub.add_parser("fit", help="fit train-only tokenizer")
    tfit.add_argument("--config", required=True)
    tfit.add_argument("--fold", default="D1")
    tfit.add_argument("--synthetic", action="store_true")
    tfit.add_argument("--method", choices=("kmeans", "bins"), default="kmeans")
    taudit = tokenize_sub.add_parser("audit", help="audit tokenizer manifest")
    taudit.add_argument("--config", required=True)
    taudit.add_argument("--fold", default="D1")
    taudit.add_argument("--synthetic", action="store_true")
    taudit.add_argument("--method", choices=("kmeans", "bins"), default="kmeans")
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
    limits = config.raw["limits"]
    assert isinstance(limits, dict)
    _emit_json(
        {
            "status": "valid",
            "config": str(config.path),
            "root": str(config.root),
            "spec_version": config.raw["spec_version"],
            "mode": config.raw["mode"],
            "provider": config.raw["data"]["provider"],  # type: ignore[index]
            "sha256": config.sha256,
            "data_dir": str(config.data_dir),
            "artifact_dir": str(config.artifact_dir),
            "synthetic": config.raw["mode"] == "synthetic",
            "external_permissions": {
                "real_data": bool(limits["allow_real_data"]),
                "cloud": bool(limits["allow_cloud"]),
                "external_decisions": bool(limits["allow_external_decisions"]),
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
    batch = provider.fetch(plan)
    summary = summarize_raw_batch(batch)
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
    manifest_payload["manifest_path"] = str(manifest_path)
    _emit_json(manifest_payload)
    return 0


def _cmd_data_ingest(args: argparse.Namespace) -> int:
    from .data.ingest import ingest_synthetic, plan_ingest

    config = load_config(Path(args.config))
    provider = str(args.provider)
    if provider != "synthetic":
        raise ConfigError(
            f"provider {provider!r} canonical ingestion mapping is not implemented; "
            "use `research real-pilot` for exploratory local real-data study"
        )
    if args.dry_run:
        _emit_json(plan_ingest(config, provider=provider))
        return 0
    result = ingest_synthetic(config, dry_run=False)
    manifest = result.get("dataset_manifest", {})
    _emit_json(
        {
            "status": result["status"],
            "provider": result["provider"],
            "synthetic": result["synthetic"],
            "dry_run": False,
            "store_root": result["store_root"],
            "dataset_manifest_path": result["dataset_manifest_path"],
            "dataset_sha256": manifest.get("dataset_sha256"),
            "partition_count": manifest.get("partition_count"),
            "table_row_counts": result.get("canonical_row_counts", {}),
            "raw_row_counts": result.get("raw_row_counts", {}),
            "quarantine_rows": result.get("quarantine_rows", 0),
            "rights_scope_id": manifest.get("rights_scope_id"),
            "lineage": result.get("lineage", {}),
        }
    )
    return 0


def _cmd_data_audit(args: argparse.Namespace) -> int:
    from .data.audit import run_audit
    from .data.ingest import canonical_store_for_config

    config = load_config(Path(args.config))
    provider = str(args.provider)
    store = canonical_store_for_config(config, provider=provider)
    report = run_audit(store, config, build_snapshots=True, write_report=True)
    _emit_json(report)
    return 0


def _cmd_splits_build(args: argparse.Namespace) -> int:
    from .data.ingest import canonical_store_for_mode
    from .data.splits import write_split_samples

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    store = canonical_store_for_mode(config, synthetic=synthetic)
    result = write_split_samples(
        config,
        store,
        fold_id=str(args.fold),
        synthetic=synthetic,
    )
    _emit_json(result)
    return 0


def _cmd_features_build(args: argparse.Namespace) -> int:
    from .features.dataset import build_features

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    result = build_features(
        config,
        fold_id=str(args.fold),
        synthetic=synthetic,
    )
    _emit_json(result)
    return 0


def _cmd_features_audit(args: argparse.Namespace) -> int:
    from .features.dataset import audit_features

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    report = audit_features(
        config,
        fold_id=str(args.fold),
        synthetic=synthetic,
    )
    _emit_json(report)
    return 0


def _cmd_labels_build(args: argparse.Namespace) -> int:
    from .features.labels import build_labels

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        build_labels(config, fold_id=str(args.fold), synthetic=synthetic)
    )
    return 0


def _cmd_train_baseline(args: argparse.Namespace) -> int:
    from .models.baselines import train_baselines

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    result = train_baselines(
        config,
        fold_id=str(args.fold),
        models=str(args.model),
        synthetic=synthetic,
    )
    _emit_json(result)
    return 0


def _cmd_train_jepa(args: argparse.Namespace) -> int:
    from .models.trainer import train_jepa

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    result = train_jepa(
        config,
        fold_id=str(args.fold),
        synthetic=synthetic,
        steps=int(args.steps),
        device=str(args.device),
        seed=args.seed,
        resume=bool(args.resume),
        stop_after=args.stop_after,
    )
    _emit_json(result)
    return 0


def _cmd_train_supervised(args: argparse.Namespace) -> int:
    from .models.trainer import train_supervised

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    result = train_supervised(
        config,
        fold_id=str(args.fold),
        synthetic=synthetic,
        steps=int(args.steps),
        device=str(args.device),
        seed=args.seed,
        resume=bool(args.resume),
        stop_after=args.stop_after,
    )
    _emit_json(result)
    return 0


def _cmd_model_audit(args: argparse.Namespace) -> int:
    from .models.trainer import audit_jepa

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    result = audit_jepa(
        config,
        fold_id=str(args.fold),
        synthetic=synthetic,
        device=str(args.device),
    )
    _emit_json(result)
    return 0


def _cmd_research_preregister(args: argparse.Namespace) -> int:
    from .research.preregistration import build_preregistration

    config = load_config(Path(args.config))
    result = build_preregistration(
        config,
        hypothesis=str(args.hypothesis),
        dry_run=bool(args.dry_run),
    )
    _emit_json(result)
    return 0


def _cmd_research_walkforward(args: argparse.Namespace) -> int:
    from .research.walkforward import run_synthetic_walkforward

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    folds = args.folds
    if folds is None:
        evaluation = config.raw["evaluation"]
        sealed = str(evaluation["sealed_holdout"])  # type: ignore[index]
        folds = ",".join(
            str(item["id"])
            for item in evaluation["folds"]  # type: ignore[index]
            if str(item["id"]) != sealed
        )
    result = run_synthetic_walkforward(
        config,
        folds=str(folds),
        synthetic=synthetic,
    )
    _emit_json(result)
    return 0


def _cmd_research_report(args: argparse.Namespace) -> int:
    from .research.report import build_development_report

    config = load_config(Path(args.config))
    result = build_development_report(config, stage=str(args.stage))
    _emit_json(result)
    return 0


def _cmd_research_queue(args: argparse.Namespace) -> int:
    from .registry import build_research_queue

    config = load_config(Path(args.config))
    result = build_research_queue(config, dry_run=bool(args.dry_run))
    _emit_json(result)
    return 0


def _cmd_research_propose(args: argparse.Namespace) -> int:
    from .research.expansion import propose_expansion

    config = load_config(Path(args.config))
    _emit_json(
        propose_expansion(
            config,
            hypothesis=str(args.hypothesis),
            dry_run=bool(args.dry_run),
        )
    )
    return 0


def _cmd_research_real_pilot(args: argparse.Namespace) -> int:
    from .real_research import run_real_pilot

    config = load_config(Path(args.config))
    _emit_json(
        run_real_pilot(
            config,
            raw_root=str(args.raw_root),
            folds=None if args.folds is None else str(args.folds),
        )
    )
    return 0


def _cmd_research_jepa_test(args: argparse.Namespace) -> int:
    from .jepa_real_test import run_jepa_test

    config = load_config(Path(args.config))
    seeds = tuple(
        int(item.strip())
        for item in str(args.seeds).split(",")
        if item.strip()
    )
    _emit_json(
        run_jepa_test(
            config,
            raw_root=str(args.raw_root),
            fold_id=str(args.fold),
            seeds=seeds,
            pretrain_epochs=int(args.pretrain_epochs),
            supervised_epochs=int(args.supervised_epochs),
            finetune_epochs=int(args.finetune_epochs),
            learning_rate=float(args.learning_rate),
        )
    )
    return 0


def _cmd_world_fit(args: argparse.Namespace) -> int:
    from .world.scenario import fit_world_residual_library

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        fit_world_residual_library(
            config, fold_id=str(args.fold), synthetic=synthetic
        )
    )
    return 0


def _cmd_world_simulate(args: argparse.Namespace) -> int:
    from .world.scenario import simulate_world

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        simulate_world(
            config,
            asset_id=str(args.asset),
            paths=int(args.paths),
            seed=int(args.seed),
            fold_id=str(args.fold),
            synthetic=synthetic,
        )
    )
    return 0


def _cmd_world_evaluate(args: argparse.Namespace) -> int:
    from .world.scenario import evaluate_synthetic_world

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        evaluate_synthetic_world(
            config, fold_id=str(args.fold), synthetic=synthetic
        )
    )
    return 0


def _cmd_profiles_fit(args: argparse.Namespace) -> int:
    from .profiles import fit_profiles

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(fit_profiles(config, fold_id=str(args.fold), synthetic=synthetic))
    return 0


def _cmd_memory_build(args: argparse.Namespace) -> int:
    from .memory import build_memory_index

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(build_memory_index(config, fold_id=str(args.fold), synthetic=synthetic))
    return 0


def _cmd_memory_query(args: argparse.Namespace) -> int:
    from .memory import query_memory

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        query_memory(
            config,
            asset_id=str(args.asset),
            as_of=str(args.as_of),
            fold_id=str(args.fold),
            synthetic=synthetic,
            k=int(args.k),
        )
    )
    return 0


def _cmd_shadow_replay(args: argparse.Namespace) -> int:
    from .shadow import run_shadow_replay

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(run_shadow_replay(config, synthetic=synthetic))
    return 0


def _cmd_shadow_status(args: argparse.Namespace) -> int:
    from .shadow import shadow_status

    config = load_config(Path(args.config))
    _emit_json(shadow_status(config))
    return 0


def _cmd_economic_replay(args: argparse.Namespace) -> int:
    from .economic.replay import run_synthetic_economic_replay

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        run_synthetic_economic_replay(
            config, fold_id=str(args.fold), synthetic=synthetic
        )
    )
    return 0


def _cmd_economic_report(args: argparse.Namespace) -> int:
    from .economic.replay import build_economic_report

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        build_economic_report(config, fold_id=str(args.fold), synthetic=synthetic)
    )
    return 0


def _cmd_decision_check(args: argparse.Namespace) -> int:
    from .decision.policy import decision_check

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(
        decision_check(
            config,
            provider=str(args.provider),
            mock=bool(args.mock),
            synthetic=synthetic,
        )
    )
    return 0


def _cmd_api_check(args: argparse.Namespace) -> int:
    from .api import api_check

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(api_check(config, synthetic=synthetic))
    return 0


def _cmd_studio_report(args: argparse.Namespace) -> int:
    from .studio import build_studio_report

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    _emit_json(build_studio_report(config, synthetic=synthetic))
    return 0


def _cmd_registry_init(args: argparse.Namespace) -> int:
    from .registry import init_registry

    config = load_config(Path(args.config))
    _emit_json(init_registry(config))
    return 0


def _cmd_registry_list(args: argparse.Namespace) -> int:
    from .registry import registry_list

    config = load_config(Path(args.config))
    _emit_json(registry_list(config))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluation.walkforward import evaluate_baselines

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    report = evaluate_baselines(
        config, fold_id=str(args.fold), synthetic=synthetic
    )
    _emit_json(report)
    return 0


def _cmd_tokenize_fit(args: argparse.Namespace) -> int:
    from .tokenizers.pipeline import tokenize_fit

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    result = tokenize_fit(
        config,
        fold_id=str(args.fold),
        method=str(args.method),
        synthetic=synthetic,
    )
    _emit_json(result)
    return 0


def _cmd_tokenize_audit(args: argparse.Namespace) -> int:
    from .tokenizers.pipeline import tokenize_audit

    config = load_config(Path(args.config))
    synthetic = bool(args.synthetic) or config.raw["mode"] == "synthetic"
    report = tokenize_audit(
        config,
        fold_id=str(args.fold),
        method=str(args.method),
        synthetic=synthetic,
    )
    _emit_json(report)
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
        if args.command == "data" and args.data_command == "ingest":
            return _cmd_data_ingest(args)
        if args.command == "data" and args.data_command == "audit":
            return _cmd_data_audit(args)
        if args.command == "splits" and args.splits_command == "build":
            return _cmd_splits_build(args)
        if args.command == "features" and args.features_command == "build":
            return _cmd_features_build(args)
        if args.command == "features" and args.features_command == "audit":
            return _cmd_features_audit(args)
        if args.command == "labels" and args.labels_command == "build":
            return _cmd_labels_build(args)
        if args.command == "train" and args.train_command == "baseline":
            return _cmd_train_baseline(args)
        if args.command == "train" and args.train_command == "jepa":
            return _cmd_train_jepa(args)
        if args.command == "train" and args.train_command == "supervised":
            return _cmd_train_supervised(args)
        if args.command == "model" and args.model_command == "audit":
            return _cmd_model_audit(args)
        if args.command == "research" and args.research_command == "preregister":
            return _cmd_research_preregister(args)
        if args.command == "research" and args.research_command == "walkforward":
            return _cmd_research_walkforward(args)
        if args.command == "research" and args.research_command == "report":
            return _cmd_research_report(args)
        if args.command == "research" and args.research_command == "queue":
            return _cmd_research_queue(args)
        if args.command == "research" and args.research_command == "propose":
            return _cmd_research_propose(args)
        if args.command == "research" and args.research_command == "real-pilot":
            return _cmd_research_real_pilot(args)
        if args.command == "research" and args.research_command == "jepa-test":
            return _cmd_research_jepa_test(args)
        if args.command == "registry" and args.registry_command == "init":
            return _cmd_registry_init(args)
        if args.command == "registry" and args.registry_command == "list":
            return _cmd_registry_list(args)
        if args.command == "world" and args.world_command == "fit":
            return _cmd_world_fit(args)
        if args.command == "world" and args.world_command == "simulate":
            return _cmd_world_simulate(args)
        if args.command == "world" and args.world_command == "evaluate":
            return _cmd_world_evaluate(args)
        if args.command == "profiles" and args.profiles_command == "fit":
            return _cmd_profiles_fit(args)
        if args.command == "memory" and args.memory_command == "build":
            return _cmd_memory_build(args)
        if args.command == "memory" and args.memory_command == "query":
            return _cmd_memory_query(args)
        if args.command == "shadow" and args.shadow_command == "replay":
            return _cmd_shadow_replay(args)
        if args.command == "shadow" and args.shadow_command == "status":
            return _cmd_shadow_status(args)
        if args.command == "economic" and args.economic_command == "replay":
            return _cmd_economic_replay(args)
        if args.command == "economic" and args.economic_command == "report":
            return _cmd_economic_report(args)
        if args.command == "decision" and args.decision_command == "check":
            return _cmd_decision_check(args)
        if args.command == "api" and args.api_command == "check":
            return _cmd_api_check(args)
        if args.command == "studio" and args.studio_command == "report":
            return _cmd_studio_report(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "tokenize" and args.tokenize_command == "fit":
            return _cmd_tokenize_fit(args)
        if args.command == "tokenize" and args.tokenize_command == "audit":
            return _cmd_tokenize_audit(args)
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
