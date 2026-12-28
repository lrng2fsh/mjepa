"""Offline truthful Markdown/HTML research Studio report (M13)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .config import config_raw
from .provenance import atomic_write_json, sha256_file
from .types import LoadedConfig


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _artifact_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    return {
        "path": str(path),
        "exists": True,
        "sha256": sha256_file(path),
    }


def _md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def build_studio_report(
    config: LoadedConfig,
    *,
    synthetic: bool = False,
) -> dict[str, Any]:
    raw = config_raw(config)
    evaluation = raw["evaluation"]
    assert isinstance(evaluation, dict)
    artifact_dir = config.artifact_dir
    evaluation_path = artifact_dir / "D1_baseline_synthetic" / "evaluation.json"
    model_audit_path = artifact_dir / "D1_jepa_synthetic" / "audit.json"
    research_path = artifact_dir / "research" / "development_report.json"
    tokenizer_path = artifact_dir / "tokenizers" / "D1_synthetic" / "kmeans" / "manifest.json"
    evaluation_report = _load_json(evaluation_path)
    model_audit = _load_json(model_audit_path)
    research_report = _load_json(research_path)
    tokenizer = _load_json(tokenizer_path)

    metrics_rows: list[dict[str, Any]] = []
    if evaluation_report is not None:
        for item in evaluation_report.get("metrics", []):
            if not isinstance(item, dict):
                continue
            metrics_rows.append(
                {
                    "key": item.get("key"),
                    "loss": item.get("loss"),
                    "day_count": item.get("day_count"),
                    "coverage_q10_q90": item.get("coverage_q10_q90"),
                    "calibration_status": item.get("calibration_status"),
                }
            )
    status = "INCONCLUSIVE"
    if evaluation_report is not None:
        status = str(evaluation_report.get("status", "INCONCLUSIVE"))
    model_status = (
        str(model_audit.get("status", "UNAVAILABLE"))
        if model_audit is not None
        else "UNAVAILABLE"
    )
    if model_audit is not None:
        collapse_status = (
            "collapsed"
            if model_audit.get("collapse", {}).get("collapsed")
            else "not_collapsed"
        )
    else:
        collapse_status = "UNAVAILABLE"
    research_status = (
        str(research_report.get("status", "BLOCKED"))
        if research_report is not None
        else "BLOCKED"
    )

    lines = [
        "# MJEPA research Studio report (offline)",
        "",
        "This report is artifact-backed and read-only. Synthetic results are not",
        "market evidence; no actual future outcome is shown before availability.",
        "",
        "## Provenance and status",
        "",
        f"- config_sha256: `{config.sha256}`",
        f"- mode: `{raw['mode']}`",
        f"- synthetic_report: `{bool(synthetic or raw['mode'] == 'synthetic')}`",
        f"- baseline_status: **{status}**",
        f"- model_audit_status: **{model_status}**",
        f"- collapse_status: `{collapse_status}`",
        f"- research_development_status: **{research_status}**",
        f"- sealed_holdout: `{evaluation.get('sealed_holdout')}` "
        f"(unlocked={bool(evaluation.get('holdout_unlocked', False))})",
        "- F accessed: `false`",
        "",
        "## Baseline metrics (D1 synthetic, common evaluation cohort)",
        "",
        "All values are synthetic offline estimates. D1 evaluation has 19 sessions",
        "below the preregistered 60-session minimum; intervals/gates are INCONCLUSIVE.",
        "",
        "| model:variant | pinball loss | days | coverage q10-q90 | calibration |",
        "|---|---:|---:|---:|---|",
    ]
    if metrics_rows:
        for row in metrics_rows:
            loss = row["loss"]
            loss_text = f"{float(loss):.6f}" if isinstance(loss, (int, float)) else "unavailable"
            coverage = row["coverage_q10_q90"]
            coverage_text = (
                f"{float(coverage):.4f}"
                if isinstance(coverage, (int, float))
                else "unavailable"
            )
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_escape(row["key"]),
                        loss_text,
                        _md_escape(row["day_count"]),
                        coverage_text,
                        _md_escape(row["calibration_status"]),
                    ]
                )
                + " |"
            )
    else:
        lines.append("| unavailable | unavailable | unavailable | unavailable | unavailable |")
    lines.extend(
        [
            "",
            "## Model integrity and controls",
            "",
        ]
    )
    if model_audit is not None:
        collapse = model_audit.get("collapse", {})
        controls = model_audit.get("synthetic_controls", {})
        audit_info = model_audit.get("audit", {})
        collapse_summary = {
            key: collapse.get(key)
            for key in (
                "collapsed",
                "effective_rank",
                "median_feature_std",
                "mean_pairwise_cosine",
                "reasons",
            )
        }
        lines.extend(
            [
                f"- audit status: `{model_status}`; "
                f"samples={audit_info.get('sample_count')} "
                f"sessions={audit_info.get('session_count')}",
                "- parameter report: "
                f"`{json.dumps(model_audit.get('params', {}), sort_keys=True)}`",
                "- collapse: "
                f"`{json.dumps(collapse_summary, sort_keys=True)}`",
                f"- synthetic controls: status=`{controls.get('status')}` "
                f"positive={controls.get('positive_control_passed')} "
                f"null_no_robust_alpha={controls.get('null_no_robust_alpha')}",
                f"- target frozen: `{model_audit.get('target_frozen')}`; "
                "EMA differs from online: "
                f"`{model_audit.get('target_ema_differs_from_online')}`",
            ]
        )
    else:
        lines.append("- model audit artifact unavailable; no model quality claim is made.")
    lines.extend(["", "## Research and tokenizer artifacts", ""])
    if research_report is not None:
        lines.append(
            f"- development report: status **{research_status}**, real_data_blocked="
            f"`{research_report.get('real_data_blocked')}`, scientific_pass="
            f"`{research_report.get('scientific_pass')}`"
        )
    else:
        lines.append("- development report unavailable; status treated as BLOCKED.")
    if tokenizer is not None:
        diagnostics = tokenizer.get("diagnostics", {})
        lines.append(
            f"- tokenizer: method=`{tokenizer.get('method')}` k=`{tokenizer.get('k')}` "
            f"fit_hash=`{tokenizer.get('fit_hash')}` dead_codes=`{diagnostics.get('dead_codes')}` "
            f"ood_fraction=`{diagnostics.get('ood_fraction')}`"
        )
    else:
        lines.append("- tokenizer manifest unavailable.")
    artifact_lines = [
        "",
        "## Surface quality and missingness",
        "",
        "Surface heatmaps are intentionally not fabricated in this text report;",
        "see feature manifests for exact mask counts/coverage by asset/day and",
        "invalid-reason waterfall. Missing cells are represented as missing,",
        "never as synthetic zero quotes.",
        "",
        "## Artifacts",
        "",
    ]
    for label, artifact_path in (
        ("baseline evaluation", evaluation_path),
        ("model audit", model_audit_path),
        ("development report", research_path),
        ("tokenizer manifest", tokenizer_path),
    ):
        artifact_lines.append(
            f"- {label}: "
            f"`{json.dumps(_artifact_summary(artifact_path), sort_keys=True)}`"
        )
    lines.extend(
        [
            *artifact_lines,
            "",
            "## Truthfulness notes",
            "",
            "- Synthetic vs real is explicit; real-research artifacts are labelled non-synthetic.",
            "- No trading or broker actions exist in this report or API.",
            "- No future actual values are displayed; calibration actuals only mature offline.",
            "- Negative and inconclusive results are preserved, not hidden.",
        ]
    )
    markdown = "\n".join(lines) + "\n"
    html_body = "<pre>" + html.escape(markdown) + "</pre>"
    html_document = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>MJEPA research Studio report</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;"
        "padding:0 1rem;line-height:1.45}pre{white-space:pre-wrap;background:#f7f7f7;"
        "padding:1rem;border:1px solid #ddd}</style></head><body>"
        "<h1>MJEPA research Studio report (offline)</h1>"
        + html_body
        + "</body></html>"
    )
    report_dir = artifact_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    md_path = report_dir / "studio_report.md"
    html_path = report_dir / "studio_report.html"
    md_path.write_text(markdown, encoding="utf-8")
    html_path.write_text(html_document, encoding="utf-8")
    summary = {
        "schema_version": "1.0",
        "status": "ok",
        "synthetic": bool(synthetic or raw["mode"] == "synthetic"),
        "baseline_status": status,
        "model_audit_status": model_status,
        "research_status": research_status,
        "scientific_pass": False,
        "metrics_rendered": len(metrics_rows),
        "markdown_path": str(md_path),
        "html_path": str(html_path),
        "markdown_sha256": sha256_file(md_path),
        "html_sha256": sha256_file(html_path),
        "no_future_actuals": True,
        "rights_notes": [
            "synthetic-local aggregate artifacts only",
            "real-data surface/quote payloads not exported",
            "no trading UI or broker endpoints",
        ],
        "notes": [
            "offline static report; no external analytics or telemetry",
            "status values are copied from artifacts, missing artifacts are explicit",
        ],
    }
    manifest_path = report_dir / "studio_report_manifest.json"
    atomic_write_json(manifest_path, summary, canonical=True)
    return {**summary, "manifest_path": str(manifest_path)}


__all__ = ["build_studio_report"]
